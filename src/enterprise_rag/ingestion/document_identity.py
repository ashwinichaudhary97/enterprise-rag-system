"""Deterministic identities for raw document records."""

import hashlib
import json


def compute_content_hash(content: str) -> str:
    """Return the SHA-256 fingerprint of the original content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_record_id(
    doc_id: str,
    source_type: str,
    title: str,
    content: str,
) -> str:
    """Identify a distinct record without changing its original document ID."""
    payload = json.dumps(
        [doc_id, source_type, title, content],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
