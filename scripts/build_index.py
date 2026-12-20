"""Build a reproducible dense and sparse Qdrant index."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from enterprise_rag.indexing.embeddings import DenseEmbedder
from enterprise_rag.indexing.qdrant_index import (
    build_points,
    count_points,
    create_client,
    ensure_collection,
    ensure_payload_indexes,
    upsert_points,
)
from enterprise_rag.indexing.representation import build_representation
from enterprise_rag.indexing.sparse_embeddings import SparseEmbedder
from enterprise_rag.ingestion.chunking import Chunk, chunk_document
from enterprise_rag.ingestion.dataset_preparation import sha256_file
from enterprise_rag.ingestion.tokenizer import load_tokenizer

CHUNK_SCHEMA = pa.schema(
    [
        ("chunk_id", pa.string()),
        ("record_id", pa.string()),
        ("doc_id", pa.string()),
        ("source_type", pa.string()),
        ("title", pa.string()),
        ("chunk_index", pa.int32()),
        ("text", pa.string()),
        ("token_count", pa.int32()),
    ]
)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def iter_chunks(path, batch_size):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        yield [Chunk(**row) for row in batch.to_pylist()]


def prepare_chunks(corpus_path, chunk_path, config):
    from dataclasses import asdict

    embedding = config["embedding"]
    chunking = config["chunking"]

    if chunking["strategy"] not in {"fixed", "source_aware"}:
        raise ValueError("Unsupported chunking strategy")

    tokenizer = load_tokenizer(
        embedding["model_id"],
        embedding["revision"],
    )

    temporary = chunk_path.with_suffix(".building")
    records = 0
    chunks = 0

    try:
        with pq.ParquetWriter(temporary, CHUNK_SCHEMA, compression="zstd") as writer:
            for batch in pq.ParquetFile(corpus_path).iter_batches(batch_size=256):
                rows = []

                for record in batch.to_pylist():
                    generated = chunk_document(
                        record,
                        tokenizer,
                        chunk_size=chunking["chunk_size"],
                        overlap=chunking["overlap"],
                        max_input_tokens=embedding["max_input_tokens"],
                        content_field=chunking["content_field"],
                        strategy=chunking["strategy"],
                        min_boundary_fraction=chunking.get("min_boundary_fraction", 0.75),
                    )

                    rows.extend(asdict(chunk) for chunk in generated)
                    records += 1
                    chunks += len(generated)

                writer.write_table(pa.Table.from_pylist(rows, schema=CHUNK_SCHEMA))

                if records % 1024 == 0:
                    print(f"Chunked {records:,} records", flush=True)

        temporary.replace(chunk_path)

    finally:
        temporary.unlink(missing_ok=True)

    return records, chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    started = time.perf_counter()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    corpus_path = args.corpus_dir / "corpus.parquet"
    manifest_path = args.corpus_dir / "corpus_manifest.json"

    corpus_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    trusted_manifest_path = Path(f"data/manifests/corpus_{config['corpus']['size']}_manifest.json")

    trusted_manifest = json.loads(trusted_manifest_path.read_text(encoding="utf-8"))

    if corpus_manifest != trusted_manifest:
        raise ValueError("Corpus manifest differs from repository manifest")

    expected = corpus_manifest["corpus_statistics"]["files"]["corpus.parquet"]

    corpus_hash = sha256_file(corpus_path)

    if corpus_hash != expected["sha256"] or corpus_path.stat().st_size != expected["size_bytes"]:
        raise ValueError("Corpus integrity verification failed")

    expected_records = corpus_manifest["corpus_statistics"]["records"]

    if expected_records != config["corpus"]["size"]:
        raise ValueError("Corpus size does not match configuration")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    identity = {
        "corpus_sha256": corpus_hash,
        "project_commit": commit,
        "lock_sha256": sha256_file(Path("uv.lock")),
        "chunking": config["chunking"],
        "embedding": config["embedding"],
        "sparse": config["sparse"],
        "qdrant": config["qdrant"],
    }

    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()

    collection = f"enterprise_rag_{expected_records}_{fingerprint[:16]}"

    output = args.output_dir / fingerprint[:16]
    output.mkdir(parents=True, exist_ok=True)

    chunk_path = output / "chunks.parquet"
    chunk_manifest_path = output / "chunk_manifest.json"

    print("Corpus integrity: PASSED")
    print("Collection:", collection)
    print("Output directory:", output)

    if chunk_path.exists() and chunk_manifest_path.exists():
        chunk_manifest = json.loads(chunk_manifest_path.read_text(encoding="utf-8"))

        if chunk_manifest["fingerprint"] != fingerprint or chunk_manifest["sha256"] != sha256_file(
            chunk_path
        ):
            raise ValueError("Existing chunk artifact is incompatible")

        records = chunk_manifest["records"]
        chunk_count = chunk_manifest["chunks"]

        print("Verified existing chunk artifact")

    else:
        records, chunk_count = prepare_chunks(corpus_path, chunk_path, config)

        chunk_manifest = {
            "fingerprint": fingerprint,
            "records": records,
            "chunks": chunk_count,
            "sha256": sha256_file(chunk_path),
        }

        write_json(chunk_manifest_path, chunk_manifest)

    if records != expected_records or chunk_count <= 0:
        raise ValueError("Unexpected chunk preparation counts")

    print(f"Prepared {chunk_count:,} chunks from {records:,} records")

    chunking = config["chunking"]
    embedding = config["embedding"]

    dense_metadata = chunking.get("dense_metadata", {})
    sparse_metadata = chunking.get("sparse_metadata", {})

    representation_tokenizer = load_tokenizer(
        embedding["model_id"],
        embedding["revision"],
    )

    def represent(chunk, metadata):
        return build_representation(
            chunk,
            representation_tokenizer,
            metadata_max_tokens=chunking.get("metadata_max_tokens", 64),
            max_input_tokens=embedding["max_input_tokens"],
            **metadata,
        )

    sparse = SparseEmbedder(**config["sparse"])

    average_length = sparse.fit_average_length(
        represent(chunk, sparse_metadata)
        for batch in iter_chunks(chunk_path, 512)
        for chunk in batch
    )

    print("BM25 average chunk length:", average_length)

    dense = DenseEmbedder(
        **config["embedding"],
        device=args.device,
    )

    qdrant = config["qdrant"]
    dimension = config["embedding"]["dimension"]

    vector_config = {
        "dimension": dimension,
        "dense_name": qdrant["dense_vector_name"],
        "sparse_name": qdrant["sparse_vector_name"],
    }

    client = create_client(timeout=qdrant["timeout"])

    uploaded = 0
    empty_sparse = 0
    indexing_started = time.perf_counter()

    try:
        ensure_collection(client, collection, **vector_config)
        ensure_payload_indexes(client, collection)

        for batch in iter_chunks(chunk_path, qdrant["batch_size"]):
            dense_texts = [represent(chunk, dense_metadata) for chunk in batch]

            sparse_texts = (
                dense_texts
                if dense_metadata == sparse_metadata
                else [represent(chunk, sparse_metadata) for chunk in batch]
            )

            dense_vectors = dense.embed_documents(dense_texts)
            sparse_vectors = sparse.embed_documents(sparse_texts)

            empty_sparse += sum(not vector.indices for vector in sparse_vectors)

            points = build_points(
                batch,
                dense_vectors,
                sparse_vectors,
                **vector_config,
            )

            uploaded += upsert_points(
                client,
                collection,
                points,
                batch_size=qdrant["batch_size"],
                max_attempts=qdrant["max_attempts"],
            )

            if uploaded % 2048 == 0 or uploaded == chunk_count:
                elapsed = time.perf_counter() - indexing_started

                print(
                    f"Indexed {uploaded:,}/{chunk_count:,} chunks "
                    f"({uploaded / elapsed:.1f} chunks/sec)",
                    flush=True,
                )

        actual_count = count_points(client, collection)

        if uploaded != chunk_count or actual_count != chunk_count:
            raise RuntimeError("Indexed point count mismatch")

        query = "authentication timeout"

        dense_hits = client.query_points(
            collection_name=collection,
            query=dense.embed_queries([query])[0].tolist(),
            using=qdrant["dense_vector_name"],
            limit=3,
            with_payload=True,
        ).points

        sparse_hits = client.query_points(
            collection_name=collection,
            query=sparse.embed_queries([query])[0],
            using=qdrant["sparse_vector_name"],
            limit=3,
            with_payload=True,
        ).points

        if not dense_hits or not sparse_hits:
            raise RuntimeError("Index retrieval smoke test failed")

        manifest = {
            "schema_version": 1,
            "fingerprint": fingerprint,
            "identity": identity,
            "collection": collection,
            "records": records,
            "chunks": chunk_count,
            "chunk_sha256": chunk_manifest["sha256"],
            "indexed_points": actual_count,
            "bm25_average_length": average_length,
            "empty_sparse_vectors": empty_sparse,
            "device": args.device,
            "indexing_seconds": round(time.perf_counter() - indexing_started, 2),
            "total_seconds": round(time.perf_counter() - started, 2),
        }

        write_json(output / "index_manifest.json", manifest)

        print("Dense retrieval: PASSED")
        print("Sparse retrieval: PASSED")
        print(json.dumps(manifest, indent=2))
        print("Corpus indexing: PASSED")

    finally:
        client.close()


if __name__ == "__main__":
    main()
