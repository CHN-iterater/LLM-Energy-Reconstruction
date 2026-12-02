"""Reproduce archived prediction/evaluation artefacts without source-tree paths."""

import argparse
from pathlib import Path

from llm_energy.artifacts import DATA, write_json
from llm_energy.evaluation import evaluate
from llm_energy.reconstruction.adapter import discover_graphs, load_records
from llm_energy.verification import verify_paper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = load_records(discover_graphs(DATA / "graphs"))
    verification = verify_paper()
    write_json(args.output / "verification.json", verification)
    evaluate(records, DATA / "expected_predictions.csv", args.output / "evaluation")
    print("Archived replay and model-held-out evaluation completed.")


if __name__ == "__main__":
    main()
