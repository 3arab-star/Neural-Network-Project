"""Reproduce test metrics for the saved Milestone 4 deployment model."""

import argparse
from pathlib import Path

import numpy as np

from .data import model_inputs
from .milestone4_data import load_splits
from .milestone4_evaluate import save_evaluation
from .milestone4_predict import load_predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "milestone4" / "model")
    parser.add_argument("--output", type=Path, default=ROOT / "milestone4" / "reproduced")
    args = parser.parse_args()
    splits = load_splits(42)
    model, pre, metadata = load_predictor(args.model_dir)
    encoded = pre.transform(splits.X_test)
    inputs = model_inputs(encoded, pre, metadata["architecture"])
    probabilities = model.predict(inputs, batch_size=256, verbose=0).reshape(-1)
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predictions")
    metrics = save_evaluation(splits.y_test, probabilities, metadata["threshold"],
                              args.output, splits.X_test)
    print(f"Test accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}, "
          f"ROC-AUC {metrics['roc_auc']:.4f}. Saved to {args.output}")


if __name__ == "__main__":
    main()
