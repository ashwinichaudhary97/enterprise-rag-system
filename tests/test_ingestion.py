from unittest.mock import patch

from enterprise_rag.ingestion.data_loader import load_questions, stream_documents


@patch("enterprise_rag.ingestion.data_loader.load_dataset")
def test_load_questions(mock_load):
    result = load_questions("example/dataset", "test-revision")

    mock_load.assert_called_once_with(
        "example/dataset",
        "questions",
        split="test",
        revision="test-revision",
    )
    assert result is mock_load.return_value


@patch("enterprise_rag.ingestion.data_loader.load_dataset")
def test_stream_documents(mock_load):
    result = stream_documents("example/dataset", "test-revision")

    mock_load.assert_called_once_with(
        "example/dataset",
        "documents",
        split="test",
        revision="test-revision",
        streaming=True,
    )
    assert result is mock_load.return_value
