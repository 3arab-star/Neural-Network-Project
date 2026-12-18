"""Milestone 4 raw-row prediction with an explicit class confidence."""

import argparse
from pathlib import Path

import pandas as pd

from .predict import load_predictor
from .predict import predict_rows as original_predict_rows


def predict_rows(raw_rows, model, preprocessor, metadata):
    result = original_predict_rows(raw_rows, model, preprocessor, metadata)
    result["confidence"] = result["subscription_score"].where(
        result["prediction"] == "yes", 1 - result["subscription_score"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--model-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "milestone4" / "model")
    args = parser.parse_args()
    try:
        rows = pd.read_csv(args.input_csv, sep=None, engine="python")
        if rows.empty:
            raise ValueError("The input CSV must contain at least one row.")
        result = predict_rows(rows, *load_predictor(args.model_dir))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(result.to_csv(index=False, float_format="%.6f", lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
