import json

from enterprise_rag.ingestion.normalization import normalize_content


def email(body: str) -> str:
    return (
        "From: sender@example.com\n"
        "To: recipient@example.com\n"
        "Date: 2026-11-20\n"
        "Subject: Project update\n\n" + body
    )


def test_json_email_list():
    messages = [email("First message"), email("Second message")]
    raw = json.dumps(messages)

    normalized, method = normalize_content("gmail", raw)

    assert normalized == "\n\n".join(messages)
    assert method == "json_email_list"


def test_python_literal_email_list():
    messages = [email("First message"), email("Second message")]
    raw = repr(messages)

    normalized, method = normalize_content("gmail", raw)

    assert normalized == "\n\n".join(messages)
    assert method == "python_email_list"


def test_non_email_json_is_preserved():
    raw = json.dumps(["configuration", "technical notes"])

    assert normalize_content("gmail", raw) == (raw, "unchanged")


def test_empty_and_mixed_lists_are_preserved():
    for raw in ("[]", json.dumps([email("Message"), 123])):
        assert normalize_content("gmail", raw) == (raw, "unchanged")


def test_malformed_email_serialization_is_preserved():
    raw = '["From: sender@example.com\\nSubject: Incomplete'

    assert normalize_content("gmail", raw) == (raw, "unchanged")


def test_non_gmail_content_is_preserved():
    raw = 'Example code: pattern = r"\\n"'

    for source in ("slack", "github", "confluence"):
        assert normalize_content(source, raw) == (raw, "unchanged")


def test_json_decoding_preserves_literal_escapes_in_body():
    message = email(r'Use pattern = r"\n"')
    raw = json.dumps([message])

    assert normalize_content("gmail", raw) == (
        message,
        "json_email_list",
    )


def test_already_normalized_email_is_preserved():
    raw = email("Already normalized")

    assert normalize_content("gmail", raw) == (raw, "unchanged")


def test_unsupported_python_escape_is_preserved():
    raw = r"['From: sender@example.com\nSubject: Test\n\n\x41']"

    assert normalize_content("gmail", raw) == (raw, "unchanged")
