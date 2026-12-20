"""Conservative normalization of enterprise document content."""

import ast
import json
import re
import warnings

MAX_LITERAL_CHARS = 100_000

EMAIL_HEADER = re.compile(
    r"\AFrom:[^\n]+\n"
    r"(?:[^\n]*\n){0,12}?"
    r"Subject:[^\n]+",
)

# Restrict the Python fallback to familiar serialization escapes.
UNSUPPORTED_ESCAPE = re.compile(r"""\\(?![\\'"nrt])""")


def is_email_list(value: object) -> bool:
    """Check that a parsed value is a nonempty list of email messages."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(message, str) and EMAIL_HEADER.match(message) is not None
            for message in value
        )
    )


def normalize_content(
    source_type: str,
    content: str,
) -> tuple[str, str]:
    """Decode recognized email serialization without speculative repair."""
    if source_type != "gmail":
        return content, "unchanged"

    stripped = content.strip()

    if not stripped.startswith("["):
        return content, "unchanged"

    try:
        parsed = json.loads(stripped)
    except (ValueError, RecursionError):
        pass
    else:
        if is_email_list(parsed):
            return "\n\n".join(parsed), "json_email_list"

        return content, "unchanged"

    if len(stripped) > MAX_LITERAL_CHARS or UNSUPPORTED_ESCAPE.search(stripped):
        return content, "unchanged"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            warnings.simplefilter("error", SyntaxWarning)
            parsed = ast.literal_eval(stripped)
    except (
        ValueError,
        SyntaxError,
        RecursionError,
        DeprecationWarning,
        SyntaxWarning,
    ):
        return content, "unchanged"

    if is_email_list(parsed):
        return "\n\n".join(parsed), "python_email_list"

    return content, "unchanged"
