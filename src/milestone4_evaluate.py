"""Add the full classification metrics required by Milestone 4."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from .evaluate import binary_metrics as original_metrics
from .evaluate import save_evaluation as original_evaluation


def add_class_metrics(metrics, y_true, probabilities, threshold):
    predictions = np.asarray(probabilities).reshape(-1) >= threshold
    report = classification_report(y_true, predictions, labels=[0, 1],
                                   output_dict=True, zero_division=0)
    return {**metrics, "macro_f1": float(report["macro avg"]["f1-score"]),
            "per_class": {label: report[str(i)] for i, label in enumerate(("no", "yes"))}}


def binary_metrics(y_true, probabilities, threshold):
    return add_class_metrics(original_metrics(y_true, probabilities, threshold),
                             y_true, probabilities, threshold)


def save_evaluation(y_true, probabilities, threshold, output_dir, raw_features=None):
    metrics = original_evaluation(y_true, probabilities, threshold, output_dir, raw_features)
    metrics = add_class_metrics(metrics, y_true, probabilities, threshold)
    (Path(output_dir) / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics
