"""Exercise the complete corpus preparation workflow offline."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from enterprise_rag.ingestion.dataset_preparation import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prepare_dataset_and_reuse_index(tmp_path):
    dataset = {
        "id": "test/synthetic-corpus",
        "revision": "test-revision",
    }

    source_dir = tmp_path / "source"
    database = tmp_path / "corpus.sqlite"
    config_path = tmp_path / "config.yaml"
    split_path = tmp_path / "split.json"
    provenance_path = tmp_path / "provenance.json"

    documents = [
        {
            "doc_id": doc_id,
            "source_type": source,
            "title": title,
            "content": content,
        }
        for doc_id, source, title, content in [
            ("dev-evidence", "jira", "GPU", "GPU capacity is eight"),
            ("dev-evidence", "jira", "GPU", "GPU capacity update"),
            ("test-evidence", "confluence", "Storage", "Storage limit"),
            ("related1", "slack", "GPU", "GPU capacity planning"),
            ("related2", "linear", "GPU", "GPU deployment planning"),
            ("background1", "gmail", "Holiday", "Office closure"),
            ("background2", "github", "API", "Release notes"),
            ("background3", "hubspot", "Customer", "Account review"),
            ("background4", "google_drive", "Finance", "Budget report"),
            ("background5", "fireflies", "Meeting", "Team discussion"),
        ]
    ]

    questions = [
        {
            "question_id": "q1",
            "question": "What is the GPU capacity?",
            "expected_doc_ids": ["dev-evidence"],
        },
        {
            "question_id": "q2",
            "question": "What is the storage limit?",
            "expected_doc_ids": ["test-evidence"],
        },
        {
            "question_id": "q3",
            "question": "What is the office address?",
            "expected_doc_ids": [],
        },
    ]

    source_files = []

    for name, rows in [
        ("documents", documents),
        ("questions", questions),
    ]:
        filename = f"data/{name}/test.parquet"
        path = source_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)

        pq.write_table(
            pa.Table.from_pylist(rows),
            path,
        )

        source_files.append(
            {
                "filename": filename,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    provenance_path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "files": source_files,
                "parquet_metadata": {
                    "documents": {
                        "rows": len(documents),
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    split_path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "splits": {
                    "dev": ["q1"],
                    "test": ["q2", "q3"],
                },
            }
        ),
        encoding="utf-8",
    )

    config = {
        "dataset": dataset,
        "corpus": {
            "size": 7,
            "related_count": 2,
            "seed": 42,
            "lexical_index": {
                "batch_size": 3,
            },
            "mining": {
                "top_k": 10,
                "title_weight": 2.0,
                "content_weight": 1.0,
            },
        },
    }

    def run_preparation(output_dir, size):
        config["corpus"]["size"] = size

        config_path.write_text(
            yaml.safe_dump(config),
            encoding="utf-8",
        )

        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/prepare_dataset.py"),
                "--config",
                str(config_path),
                "--split",
                str(split_path),
                "--provenance",
                str(provenance_path),
                "--source-dir",
                str(source_dir),
                "--database",
                str(database),
                "--output-dir",
                str(output_dir),
            ],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert result.returncode == 0, result.stdout + result.stderr

        manifest = json.loads((output_dir / "corpus_manifest.json").read_text(encoding="utf-8"))

        rows = pq.read_table(output_dir / "corpus.parquet").to_pylist()

        with (output_dir / "selected_records.csv").open(
            encoding="utf-8",
            newline="",
        ) as handle:
            csv_rows = list(csv.DictReader(handle))

        assert len(rows) == size
        assert len(csv_rows) == size
        assert len({row["record_id"] for row in rows}) == size

        assert {row["record_id"] for row in rows} == {row["record_id"] for row in csv_rows}

        evidence = [row for row in rows if row["selection_category"] == "evidence"]

        assert len(evidence) == 3

        assert {row["doc_id"] for row in evidence} == {
            "dev-evidence",
            "test-evidence",
        }

        related = {row["doc_id"] for row in rows if row["selection_category"] == "related"}

        assert related == {"related1", "related2"}

        stats = manifest["corpus_statistics"]

        assert stats["records"] == size

        assert stats["category_counts"] == {
            "evidence": 3,
            "related": 2,
            "background": size - 5,
        }

        assert stats["evidence_coverage"] == {
            "complete": 2,
            "partial": 0,
            "missing": 0,
            "no_annotated_evidence": 1,
        }

        assert manifest["benchmark"]["dev_questions"] == 1
        assert manifest["benchmark"]["test_questions"] == 2

        assert "gold_answer" not in rows[0]
        assert "answer_facts" not in rows[0]

        for filename, metadata in stats["files"].items():
            path = output_dir / filename

            assert sha256_file(path) == metadata["sha256"]
            assert path.stat().st_size == metadata["size_bytes"]

        return result, manifest

    _first_result, first_manifest = run_preparation(
        tmp_path / "corpus_7",
        7,
    )

    assert database.exists()
    assert first_manifest["index_statistics"]["indexed_count"] == 10

    database_hash = sha256_file(database)

    second_result, second_manifest = run_preparation(
        tmp_path / "corpus_9",
        9,
    )

    assert "Validating existing lexical index" in second_result.stderr
    assert sha256_file(database) == database_hash

    assert first_manifest["index_statistics"] == second_manifest["index_statistics"]

    assert second_manifest["corpus_statistics"]["records"] == 9
