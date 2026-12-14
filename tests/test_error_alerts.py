"""Administrator alerts contain no sensitive failure data."""
import ssl

import pytest

from paulus import error_alerts, security


@pytest.fixture(autouse=True)
def alert_queue(monkeypatch):
    monkeypatch.delenv("DP_ADMIN_EMAIL", raising=False)
    while not error_alerts._QUEUE.empty():
        error_alerts._QUEUE.get_nowait()
        error_alerts._QUEUE.task_done()
    yield


def test_error_audit_queues_sanitized_alert(monkeypatch):
    monkeypatch.setenv("DP_ADMIN_EMAIL", "admin@example.test")
    monkeypatch.setenv("AGENTMAIL_INBOX_ID", "paulus@agentmail.to")
    monkeypatch.setenv("AGENTMAIL_API_KEY", "secret-api-key")
    settings, body = None, None

    def send(configured_settings, configured_body):
        nonlocal settings, body
        settings, body = configured_settings, configured_body

    monkeypatch.setattr(error_alerts, "_send", send)
    security.audit("test_error", "private value: secret-api-key")
    error_alerts.flush()
    assert settings == ("admin@example.test", "paulus@agentmail.to", "secret-api-key")
    assert "Category: test_error" in body
    assert "Location: paulus.security.audit:" in body
    assert "private value" not in body
    assert "secret-api-key" not in body
    assert "admin@example.test" not in body
    assert "Traceback" not in body


def test_alerts_are_disabled_without_all_credentials(monkeypatch):
    monkeypatch.delenv("DP_ADMIN_EMAIL", raising=False)
    monkeypatch.setenv("AGENTMAIL_INBOX_ID", "paulus@agentmail.to")
    monkeypatch.setenv("AGENTMAIL_API_KEY", "secret-api-key")
    error_alerts.report("test_error")
    assert error_alerts._QUEUE.empty()


def test_report_rejects_unsafe_metadata(monkeypatch):
    monkeypatch.setenv("DP_ADMIN_EMAIL", "admin@example.test")
    monkeypatch.setenv("AGENTMAIL_INBOX_ID", "paulus@agentmail.to")
    monkeypatch.setenv("AGENTMAIL_API_KEY", "secret-api-key")
    error_alerts.report("error: private value\nBcc: other@example.test")
    assert error_alerts._QUEUE.empty()


def test_smtp_uses_agentmail_tls_and_authentication(monkeypatch):
    calls = []

    class SMTP:
        def __init__(self, host, port, timeout, context):
            calls.append(("connect", host, port, timeout, isinstance(context, ssl.SSLContext)))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, user, password):
            calls.append(("login", user, password))

        def send_message(self, message):
            calls.append(("send", message["From"], message["To"], message.get_content()))

    monkeypatch.setattr(error_alerts.smtplib, "SMTP_SSL", SMTP)
    error_alerts._send(("admin@example.test", "paulus@agentmail.to", "key"), "Category: error")
    assert calls[0][:3] == ("connect", "smtp.agentmail.to", 465)
    assert calls[1] == ("login", "paulus@agentmail.to", "key")
    assert calls[2][1:3] == ("paulus@agentmail.to", "admin@example.test")


def test_delivery_failure_does_not_raise(monkeypatch, capsys):
    monkeypatch.setattr(error_alerts, "_send", lambda *_: (_ for _ in ()).throw(
        RuntimeError("credentials must not be printed")))
    error_alerts._deliver(("admin", "inbox", "key"), "body")
    assert "credentials" not in capsys.readouterr().err
