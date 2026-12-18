"""Export run configurations and test a precision-oriented threshold adjustment."""

import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, fbeta_score

from .milestone4_data import load_splits
from .milestone4_evaluate import binary_metrics
from .milestone4_predict import load_predictor

OUT = Path(__file__).resolve().parents[1] / "milestone4"


def main():
    log = pd.read_csv(OUT / "experiment_log.csv")
    keys = ["learning_rate", "batch_size", "optimizer", "depth", "dropout", "activation",
            "class_weights", "l2", "seed", "max_epochs", "patience"]
    for _, row in log[log.role.isin(["reference", "tuning", "ablation", "final_seed"])].iterrows():
        config = {key: row[key] for key in keys}
        for key in ("batch_size", "depth", "seed", "max_epochs", "patience"):
            config[key] = int(config[key])
        config["class_weights"] = str(config["class_weights"]).lower() == "true"
        config["role"] = row.role
        folder = OUT / "configs"
        folder.mkdir(exist_ok=True)
        (folder / f"{row.run_id}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    splits = load_splits(42)
    model, pre, metadata = load_predictor(OUT / "model")
    val = model.predict(pre.transform(splits.X_val), batch_size=256, verbose=0).reshape(-1)
    start = perf_counter()
    precision, recall, thresholds = precision_recall_curve(splits.y_val, val)
    # F0.5 gives precision more weight. Choose on validation only.
    f05 = 1.25 * precision[:-1] * recall[:-1] / np.maximum(0.25 * precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f05)])
    elapsed = perf_counter() - start
    test = model.predict(pre.transform(splits.X_test), batch_size=256, verbose=0).reshape(-1)
    original = binary_metrics(splits.y_test, test, metadata["threshold"])
    adjusted = binary_metrics(splits.y_test, test, threshold)
    result = {
        "purpose": "Exploratory fix for false positives, using validation F0.5 to choose cutoff",
        "deployed_threshold": metadata["threshold"], "alternative_threshold": threshold,
        "validation_f05": float(fbeta_score(splits.y_val, val >= threshold, beta=0.5)),
        "original_test": original, "adjusted_test": adjusted,
        "selection_seconds": elapsed, "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "deployed_model_changed": False,
    }
    path = OUT / "evaluation" / "threshold_fix.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    extra_configs = {
        "dummy": {"model": "DummyClassifier", "strategy": "most_frequent", "threshold": 0.5},
        "logistic": {"model": "LogisticRegression", "max_iter": 500,
                     "solver": "lbfgs", "threshold_selection": "validation F1"},
        "diagnostic_f05_threshold": {"model": "mlp", "source": "final_seed_42",
                                     "threshold": threshold, "selection": "validation F0.5"},
    }
    for name, config in extra_configs.items():
        (OUT / "configs" / f"{name}.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
    # Record this non-training diagnostic in the same experiment table.
    log = log[log.run_id != "diagnostic_f05_threshold"]
    row = {**metadata["config"], "run_id": "diagnostic_f05_threshold", "role": "diagnostic",
           "date_utc": result["date_utc"], "author": log.iloc[0]["author"], "model": "mlp",
           "split_seed": 42, "training_seconds": 0, "parameters": metadata["parameters"],
           "threshold": threshold}
    pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(OUT / "experiment_log.csv", index=False)
    print(f"Validation-selected alternative threshold {threshold:.4f}. Results: {path}")


if __name__ == "__main__":
    main()
