"""Score binary predictions and save plots for the experiment log."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true, probabilities):
    """Maximize validation F1, favoring the lower cutoff if scores tie."""
    probabilities = np.asarray(probabilities).reshape(-1)
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1)])


def binary_metrics(y_true, probabilities, threshold):
    """Measure ranking quality and performance at the given threshold."""
    predictions = np.asarray(probabilities).reshape(-1) >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_evaluation(y_true, probabilities, threshold, output_dir, raw_features=None):
    """Save test metrics, two diagnostic plots, and optional error examples."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(probabilities).reshape(-1)
    predictions = probabilities >= threshold
    metrics = binary_metrics(y_true, probabilities, threshold)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        y_true, predictions, labels=[0, 1], display_labels=["no", "yes"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(f"Test confusion matrix (threshold {threshold:.3f})")
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    RocCurveDisplay.from_predictions(y_true, probabilities, name="Test", ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random ranking")
    ax.set_title("Test ROC curve")
    ax.legend(loc="lower right")
    fig.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    summary = [
        "# Test error analysis",
        "",
        f"- False positives ({metrics['fp']}) are non-subscribers the model flagged for outreach.",
        f"- False negatives ({metrics['fn']}) are subscribers the model missed.",
        f"- These counts use the validation-selected cutoff of {threshold:.3f}.",
    ]
    if raw_features is not None:
        save_error_examples(raw_features, y_true, probabilities, predictions, output_dir)
        summary += [
            "",
            "The CSVs show up to five cases per error type. Cases farthest from the cutoff appear first.",
            "",
            "- [False positive examples](false_positives.csv)",
            "- [False negative examples](false_negatives.csv)",
        ]
    (output_dir / "error_analysis.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return metrics


def save_error_examples(raw_features, y_true, probabilities, predictions, output_dir):
    """Save the five most confident examples of each error type."""
    rows = raw_features.reset_index(drop=True).copy()
    rows.insert(0, "dataset_row", raw_features.index)
    rows.insert(1, "subscription_score", probabilities)
    false_positives = rows.loc[(y_true == 0) & predictions]
    false_negatives = rows.loc[(y_true == 1) & ~predictions]
    false_positives.nlargest(5, "subscription_score").to_csv(
        output_dir / "false_positives.csv", index=False
    )
    false_negatives.nsmallest(5, "subscription_score").to_csv(
        output_dir / "false_negatives.csv", index=False
    )
