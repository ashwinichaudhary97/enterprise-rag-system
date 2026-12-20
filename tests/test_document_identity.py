import hashlib

from enterprise_rag.ingestion.document_identity import (
    compute_content_hash,
    compute_record_id,
)


def test_record_id_is_deterministic():
    fields = ("doc-1", "jira", "Issue title", "Issue content")

    first = compute_record_id(*fields)
    second = compute_record_id(*fields)

    assert first == second
    assert len(first) == 64


def test_conflicting_records_have_distinct_ids():
    first = compute_record_id("doc-1", "jira", "Issue title", "Original content")
    second = compute_record_id("doc-1", "jira", "Issue title", "Updated content")

    assert first != second


def test_record_identity_includes_all_fields():
    original = ("doc-1", "jira", "Title", "Content")
    original_id = compute_record_id(*original)

    for index in range(len(original)):
        modified = list(original)
        modified[index] += "-different"

        assert compute_record_id(*modified) != original_id


def test_record_serialization_avoids_field_ambiguity():
    first = compute_record_id("ab", "c", "title", "content")
    second = compute_record_id("a", "bc", "title", "content")

    assert first != second


def test_content_hash_preserves_original_text():
    content = "Original text\\nSecond line"

    expected = hashlib.sha256(content.encode("utf-8")).hexdigest()

    assert compute_content_hash(content) == expected
    assert compute_content_hash(content) != compute_content_hash(content.replace("\\n", "\n"))


def test_unicode_content_identity():
    content = "Unicode text: \u00e9 \u4e2d"

    first = compute_record_id("doc-1", "gmail", "", content)
    second = compute_record_id("doc-1", "gmail", "", content)

    assert first == second
    assert len(compute_content_hash(content)) == 64
