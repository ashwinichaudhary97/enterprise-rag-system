"""Load benchmark questions and stream enterprise documents."""

from datasets import Dataset, IterableDataset, load_dataset


def load_questions(dataset_id: str, revision: str) -> Dataset:
    """Load benchmark questions into a local dataset."""
    return load_dataset(
        dataset_id,
        "questions",
        split="test",
        revision=revision,
    )


def stream_documents(dataset_id: str, revision: str) -> IterableDataset:
    """Stream enterprise documents without loading the full corpus into memory."""
    return load_dataset(
        dataset_id,
        "documents",
        split="test",
        revision=revision,
        streaming=True,
    )
