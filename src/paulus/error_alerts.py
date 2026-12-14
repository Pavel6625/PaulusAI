"""Best-effort, sanitized administrator alerts over AgentMail SMTP."""
import atexit
import os
import queue
import re
import smtplib
import ssl
import sys
import threading
import time
from email.message import EmailMessage

_QUEUE = queue.Queue(maxsize=100)
_LOCK = threading.Lock()
_WORKER = None
_SMTP_TIMEOUT = 5
_IDENTIFIER = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_.]*$")


def _settings():
    recipient = os.environ.get("DP_ADMIN_EMAIL", "").strip()
    inbox = os.environ.get("AGENTMAIL_INBOX_ID", "").strip()
    api_key = os.environ.get("AGENTMAIL_API_KEY", "").strip()
    return (recipient, inbox, api_key) if recipient and inbox and api_key else None


def _send(settings, body):
    recipient, inbox, api_key = settings
    message = EmailMessage()
    message["From"] = inbox
    message["To"] = recipient
    message["Subject"] = "PaulusAI error alert"
    message.set_content(body)
    with smtplib.SMTP_SSL("smtp.agentmail.to", 465, timeout=_SMTP_TIMEOUT,
                          context=ssl.create_default_context()) as smtp:
        smtp.login(inbox, api_key)
        smtp.send_message(message)


def _deliver(settings, body):
    try:
        _send(settings, body)
    except Exception:
        # Do not log SMTP exceptions: they may contain credentials or addresses.
        print("[error alerts] Email delivery failed; check AgentMail configuration.",
              file=sys.stderr)


def _work():
    while True:
        settings, body = _QUEUE.get()
        try:
            _deliver(settings, body)
        finally:
            _QUEUE.task_done()


def report(category):
    """Queue a fixed error category and caller location, never external content."""
    settings = _settings()
    if not settings:
        return
    frame = sys._getframe(1)
    module = frame.f_globals.get("__name__", "")
    function = frame.f_code.co_name
    if (not isinstance(category, str) or not _IDENTIFIER.fullmatch(category)
            or not isinstance(module, str) or not module.startswith("paulus.")
            or not _IDENTIFIER.fullmatch(module) or not _IDENTIFIER.fullmatch(function)):
        return
    body = (f"Category: {category}\nLocation: {module}.{function}:{frame.f_lineno}\n"
            "Details are omitted to protect user data and credentials. "
            "Check the service logs for more information.\n")
    global _WORKER
    with _LOCK:
        try:
            _QUEUE.put_nowait((settings, body))
        except queue.Full:
            print("[error alerts] Queue full; an alert was dropped.", file=sys.stderr)
            return
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(target=_work, name="paulus-error-alerts", daemon=True)
            _WORKER.start()


def flush(timeout=5):
    """Give queued alerts a bounded chance to finish on normal shutdown."""
    deadline = time.monotonic() + timeout
    while _QUEUE.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.01)


atexit.register(flush)
