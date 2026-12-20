"""Compare source-aware chunking with an existing fixed-window reference."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import yaml

from enterprise_rag.ingestion.boundaries import EMAIL
from enterprise_rag.ingestion.chunking import chunk_document
from enterprise_rag.ingestion.dataset_preparation import sha256_file
from enterprise_rag.ingestion.tokenizer import load_tokenizer

FROM_HEADER = re.compile(r"(?m)^From:[ \t]*\S[^\n]*")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def summarize_lengths(lengths: list[int]) -> dict:
    values = np.asarray(lengths, dtype=np.int64)

    return {
        "chunks": len(lengths),
        "total_chunk_tokens": int(values.sum()),
        "mean_tokens": float(values.mean()),
        "median_tokens": float(np.median(values)),
        "p95_tokens": float(np.percentile(values, 95)),
        "min_tokens": int(values.min()),
        "max_tokens": int(values.max()),
        "short_chunks_below_192": int((values < 192).sum()),
        "short_chunk_rate": float((values < 192).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/source_aware.yaml"),
    )
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    chunking = config["chunking"]
    embedding = config["embedding"]

    corpus_path = args.corpus_dir / "corpus.parquet"
    reference_path = args.reference_dir / "chunks.parquet"

    corpus_manifest = json.loads((args.corpus_dir / "corpus_manifest.json").read_text())
    reference_manifest = json.loads((args.reference_dir / "index_manifest.json").read_text())

    corpus_hash = sha256_file(corpus_path)
    reference_hash = sha256_file(reference_path)

    identity = reference_manifest["identity"]

    if corpus_hash != identity["corpus_sha256"]:
        raise ValueError("Reference corpus mismatch")

    if reference_hash != reference_manifest["chunk_sha256"]:
        raise ValueError("Reference chunk artifact mismatch")

    if identity["embedding"] != embedding:
        raise ValueError("Embedding configuration mismatch")

    for key in ("chunk_size", "overlap", "content_field"):
        if identity["chunking"][key] != chunking[key]:
            raise ValueError(f"Reference chunking mismatch: {key}")

    if identity["chunking"]["strategy"] != "fixed":
        raise ValueError("Expected fixed-window reference")

    args.output_dir.mkdir(parents=True, exist_ok=False)

    print("Corpus and reference hashes verified", flush=True)

    tokenizer = load_tokenizer(
        embedding["model_id"],
        embedding["revision"],
    )

    reference_hashes = set()
    reference_ids = set()
    reference_records = set()
    reference_lengths = []
    reference_sources = defaultdict(list)

    for batch in pq.ParquetFile(reference_path).iter_batches(
        batch_size=2048,
        columns=[
            "chunk_id",
            "record_id",
            "source_type",
            "text",
            "token_count",
        ],
    ):
        for row in batch.to_pylist():
            reference_hashes.add(text_hash(row["text"]))
            reference_ids.add(row["chunk_id"])
            reference_records.add(row["record_id"])
            reference_lengths.append(row["token_count"])
            reference_sources[row["source_type"]].append(row["token_count"])

    print(
        f"Reference chunks: {len(reference_lengths):,}",
        flush=True,
    )

    if len(reference_ids) != len(reference_lengths):
        raise ValueError("Duplicate reference chunk identities")

    if len(reference_lengths) != reference_manifest["chunks"]:
        raise ValueError("Reference chunk count mismatch")

    thresholds = (0.50, 0.75)

    lengths = {value: [] for value in thresholds}
    source_lengths = {value: defaultdict(list) for value in thresholds}
    input_hashes = {value: set() for value in thresholds}
    chunk_ids = {value: set() for value in thresholds}
    timings = Counter()
    reused_inputs = Counter()
    reused_ids = Counter()

    gmail = Counter()
    gmail_examples = []

    records = set()
    source_records = Counter()

    started = perf_counter()

    for batch in pq.ParquetFile(corpus_path).iter_batches(
        batch_size=128,
        columns=[
            "record_id",
            "doc_id",
            "source_type",
            "title",
            "content",
        ],
    ):
        for record in batch.to_pylist():
            record_id = record["record_id"]
            source = record["source_type"]
            text = record["content"]

            if record_id in records:
                raise ValueError("Duplicate corpus record identity")

            records.add(record_id)
            source_records[source] += 1

            if source == "gmail":
                gmail["records"] += 1

                candidates = list(FROM_HEADER.finditer(text))
                detected = {match.start() for match in EMAIL.finditer(text)}

                missed = [match for match in candidates if match.start() not in detected]

                gmail["from_header_candidates"] += len(candidates)
                gmail["detected_headers"] += len(detected)
                gmail["unmatched_candidates"] += len(missed)

                if candidates:
                    gmail["records_with_from_header"] += 1

                if detected:
                    gmail["records_with_detected_header"] += 1

                if missed:
                    gmail["records_with_unmatched_header"] += 1

                for match in missed:
                    if len(gmail_examples) >= 20:
                        break

                    gmail_examples.append(
                        {
                            "record_id": record_id,
                            "offset": match.start(),
                            "excerpt": text[match.start() : match.start() + 500],
                        }
                    )

            for threshold in thresholds:
                before = perf_counter()

                chunks = chunk_document(
                    record,
                    tokenizer,
                    chunk_size=chunking["chunk_size"],
                    overlap=chunking["overlap"],
                    max_input_tokens=embedding["max_input_tokens"],
                    content_field=chunking["content_field"],
                    strategy="source_aware",
                    min_boundary_fraction=threshold,
                )

                timings[threshold] += perf_counter() - before

                if not chunks:
                    raise ValueError("Document produced no chunks")

                for index, chunk in enumerate(chunks):
                    if chunk.record_id != record_id:
                        raise ValueError("Record identity mismatch")

                    if chunk.chunk_index != index:
                        raise ValueError("Chunk order mismatch")

                    if not 0 < chunk.token_count <= chunking["chunk_size"]:
                        raise ValueError("Chunk token budget exceeded")

                    if chunk.chunk_id in chunk_ids[threshold]:
                        raise ValueError("Duplicate chunk identity")

                    chunk_ids[threshold].add(chunk.chunk_id)

                    fingerprint = text_hash(chunk.text)

                    input_hashes[threshold].add(fingerprint)
                    lengths[threshold].append(chunk.token_count)
                    source_lengths[threshold][source].append(chunk.token_count)

                    reused_inputs[threshold] += int(fingerprint in reference_hashes)
                    reused_ids[threshold] += int(chunk.chunk_id in reference_ids)

            if len(records) % 1000 == 0:
                print(
                    f"Processed {len(records):,} records | "
                    f"50% chunks: {len(lengths[0.50]):,} | "
                    f"75% chunks: {len(lengths[0.75]):,}",
                    flush=True,
                )

    if records != reference_records:
        raise ValueError("Corpus and reference record coverage differ")

    if len(records) != reference_manifest["records"]:
        raise ValueError("Corpus record count mismatch")

    reference_summary = summarize_lengths(reference_lengths)

    summaries = [
        {
            "configuration": "fixed",
            **reference_summary,
            "unique_chunk_inputs": len(reference_hashes),
            "chunking_seconds": None,
            "chunk_count_change_pct": 0.0,
        }
    ]

    per_source = [
        {
            "configuration": "fixed",
            "source_type": source,
            "records": source_records[source],
            **summarize_lengths(values),
        }
        for source, values in sorted(reference_sources.items())
    ]

    for threshold in thresholds:
        name = f"source_aware_{int(threshold * 100)}"
        summary = summarize_lengths(lengths[threshold])

        unique_inputs = input_hashes[threshold]
        reusable_unique = len(unique_inputs & reference_hashes)

        summaries.append(
            {
                "configuration": name,
                "min_boundary_fraction": threshold,
                **summary,
                "chunking_seconds": timings[threshold],
                "chunk_count_change_pct": (summary["chunks"] / reference_summary["chunks"] - 1)
                * 100,
                "unique_chunk_inputs": len(unique_inputs),
                "reusable_chunk_inputs": reused_inputs[threshold],
                "reusable_chunk_input_rate": (reused_inputs[threshold] / summary["chunks"]),
                "reusable_unique_inputs": reusable_unique,
                "reusable_unique_input_rate": (reusable_unique / len(unique_inputs)),
                "unchanged_chunk_ids": reused_ids[threshold],
                "unchanged_chunk_id_rate": (reused_ids[threshold] / summary["chunks"]),
            }
        )

        for source, values in sorted(source_lengths[threshold].items()):
            per_source.append(
                {
                    "configuration": name,
                    "source_type": source,
                    "records": source_records[source],
                    **summarize_lengths(values),
                }
            )

    report = {
        "schema_version": 1,
        "corpus_sha256": corpus_hash,
        "reference_chunk_sha256": reference_hash,
        "reference_index_fingerprint": reference_manifest["fingerprint"],
        "records": len(records),
        "source_records": dict(source_records),
        "configuration": config,
        "thresholds": list(thresholds),
        "summaries": summaries,
        "per_source": per_source,
        "gmail_header_analysis": dict(gmail),
        "cross_threshold_unique_input_overlap": len(input_hashes[0.50] & input_hashes[0.75]),
        "elapsed_seconds": perf_counter() - started,
        "corpus_manifest_sha256": sha256_file(args.corpus_dir / "corpus_manifest.json"),
        "corpus_manifest_schema_version": corpus_manifest["schema_version"],
    }

    (args.output_dir / "chunking_analysis.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    (args.output_dir / "gmail_unmatched_examples.json").write_text(
        json.dumps(gmail_examples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== CHUNKING SUMMARY ==========")

    for summary in summaries:
        print(json.dumps(summary, indent=2))

    print("\n========== GMAIL HEADER ANALYSIS ==========")
    print(json.dumps(dict(gmail), indent=2))

    print("\n========== PER-SOURCE CHUNK COUNTS ==========")

    for source in sorted(source_records):
        print(
            f"{source:15s} "
            f"fixed={len(reference_sources[source]):6,d} "
            f"aware50={len(source_lengths[0.50][source]):6,d} "
            f"aware75={len(source_lengths[0.75][source]):6,d}"
        )

    print(f"\nAnalysis duration: {report['elapsed_seconds']:.2f}s")
    print(f"Reports saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
