"""Generate and persist a reproducible benchmark split."""

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from enterprise_rag.ingestion.benchmark_split import split_questions
from enterprise_rag.ingestion.corpus_selection import collect_required_ids
from enterprise_rag.ingestion.data_loader import load_questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/benchmark_split.json"),
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    dataset = config["dataset"]
    settings = config["benchmark"]

    questions = list(load_questions(dataset["id"], dataset["revision"]))

    splits = split_questions(
        questions,
        test_fraction=settings["test_fraction"],
        seed=settings["seed"],
    )

    lookup = {question["question_id"]: question for question in questions}

    dev_ids = set(splits["dev"])
    test_ids = set(splits["test"])

    if dev_ids & test_ids:
        raise ValueError("Question overlap between splits")

    if dev_ids | test_ids != set(lookup):
        raise ValueError("Incomplete question coverage")

    dev = [lookup[qid] for qid in splits["dev"]]
    test = [lookup[qid] for qid in splits["test"]]

    dev_evidence = collect_required_ids(dev)
    test_evidence = collect_required_ids(test)

    if dev_evidence & test_evidence:
        raise ValueError("Evidence overlap between splits")

    manifest = {
        "schema_version": 1,
        "dataset": dataset,
        "method": "stratified_group_kfold",
        "n_splits": 10,
        "seed": settings["seed"],
        "test_fraction": settings["test_fraction"],
        "total_questions": len(questions),
        "splits": splits,
        "statistics": {
            "dev_questions": len(dev),
            "test_questions": len(test),
            "dev_evidence_documents": len(dev_evidence),
            "test_evidence_documents": len(test_evidence),
            "question_id_overlap": len(dev_ids & test_ids),
            "evidence_id_overlap": len(dev_evidence & test_evidence),
            "dev_question_types": dict(Counter(q["question_type"] for q in dev)),
            "test_question_types": dict(Counter(q["question_type"] for q in test)),
        },
    }

    serialized = (
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    if args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))

        if existing != manifest:
            raise ValueError(
                "Existing benchmark manifest differs. Use a new output path for a different split."
            )

        print("Existing benchmark manifest verified.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print("Benchmark manifest created.")

    print("Output:", args.output)
    print("Development questions:", len(dev))
    print("Test questions:", len(test))
    print("Evidence overlap:", len(dev_evidence & test_evidence))


if __name__ == "__main__":
    main()
