import pytest

from app.core.redaction import redact, redact_fields


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Contact john.doe@corp.example.com asap", "Contact [EMAIL] asap"),
        ("mail a_b+tag@x.io, thanks", "mail [EMAIL], thanks"),
        ("Call me on +1-555-123-4567 please", "Call me on [PHONE] please"),
        ("desk phone (555) 123-4567", "desk phone [PHONE]"),
        ("mobile 555.123.4567", "mobile [PHONE]"),
        ("UK office +44 20 7946 0958.", "UK office [PHONE]."),
        ("server 10.20.30.40 is down", "server [IP] is down"),
        ("subnet 192.168.1.0/24 blocked", "subnet [IP] blocked"),
        ("password: Hunter2!", "password: [SECRET]"),
        ("pwd=abc123 for svc", "pwd=[SECRET] for svc"),
        ("Password = s3cr3t", "Password = [SECRET]"),
        ("use token ghp_A1b2C3d4E5f6", "use token [SECRET]"),
        ("my password is Summer2024!", "my password is [SECRET]"),
        ("api_key: AKIAXYZ", "api_key: [SECRET]"),
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9abcdef", "Authorization: Bearer [SECRET]"),
    ],
)
def test_redacts(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "P1 outage on SAP ERP",
        "upgraded client to v2.3 and 4.5.1",
        "see INC000123 and REQ004567, KB-007",
        "created 2026-11-30T12:00:00, resolved 2026-12-01",
        "password expired after 90 days",
        "Password reset requested",
        "token refresh fails with error 401",
        "PIN reset for badge",
        "Windows 10 22H2 build 19045.3803",
        "port 443 and 8080 blocked; 1,500 users affected",
        "Outlook error 0x800CCC0E",
    ],
)
def test_no_false_positives(text):
    assert redact(text) == text


def test_idempotent():
    s = "user a@b.com pwd=x1 token abcdef123456 ip 1.2.3.4 phone 555-123-4567"
    once = redact(s)
    assert redact(once) == once
    assert "a@b.com" not in once and "1.2.3.4" not in once and "x1" not in once


def test_none_and_empty():
    assert redact(None) == ""
    assert redact("") == ""


def test_redact_fields():
    rec = {"title": "pwd=abc1", "description": None, "application": "a@b.com"}
    out = redact_fields(rec)
    assert out["title"] == "pwd=[SECRET]"
    assert out["description"] is None
    assert out["application"] == "a@b.com"  # not a free-text field
