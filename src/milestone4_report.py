"""Evaluate locked configurations and generate Milestone 4 evidence."""

import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from .evaluate import choose_threshold
from .milestone4_evaluate import save_evaluation
from .models import build_baselines

OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "milestone4"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def predict(model, x):
    return model.predict(x, batch_size=256, verbose=0).reshape(-1)


def failure_category(row):
    """Descriptive flags for review, not proven causes of individual errors."""
    if row["poutcome"] == "success":
        return "Previous campaign success"
    if row["contact"] == "unknown":
        return "Unknown contact channel"
    if row["campaign"] >= 5:
        return "Repeated contacts"
    if row["pdays"] == -1:
        return "No previous contact"
    return "Other campaign history"


def error_review(splits, probabilities, threshold, directory):
    frame = splits.X_test.copy()
    frame.insert(0, "dataset_row", frame.index)
    frame["actual"] = splits.y_test.to_numpy()
    frame["predicted"] = (probabilities >= threshold).astype(int)
    frame["p_yes"] = probabilities
    frame["confidence"] = np.where(frame["predicted"] == 1, probabilities, 1 - probabilities)
    errors = frame[frame["actual"] != frame["predicted"]].copy()
    errors["error_type"] = np.where(errors["actual"] == 0, "false_positive", "false_negative")
    errors["category"] = errors.apply(failure_category, axis=1)
    # Include both error types when possible, then fill from remaining errors.
    ranked = errors.assign(distance=(errors["p_yes"] - threshold).abs()).sort_values(
        "distance", ascending=False
    )
    examples = pd.concat([ranked[ranked.error_type == t].head(12)
                          for t in ("false_positive", "false_negative")]).drop_duplicates()
    if len(examples) < 20:
        examples = pd.concat([examples, ranked.loc[~ranked.index.isin(examples.index)].head(20-len(examples))])
    examples.to_csv(directory / "review_examples.csv", index=False)
    counts = errors.groupby(["error_type", "category"]).size().rename("count")
    counts.to_csv(directory / "failure_categories.csv")
    return Counter(errors["error_type"])


def evaluate_study(splits, pre, x_train, x_val, rows, finals, author):
    out = OUT / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    x_test = np.asarray(pre.transform(splits.X_test), dtype=np.float32)
    results = []
    baseline_rows = []
    for name, estimator in build_baselines():
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        start = perf_counter()
        estimator.fit(x_train, splits.y_train)
        elapsed = perf_counter() - start
        train_p = estimator.predict_proba(x_train)[:, 1]
        val_p = estimator.predict_proba(x_val)[:, 1]
        threshold = 0.5 if name == "dummy" else choose_threshold(splits.y_val, val_p)
        from .milestone4 import validation_metrics
        train_m = validation_metrics(splits.y_train, train_p, threshold)
        val_m = validation_metrics(splits.y_val, val_p, threshold)
        metrics = save_evaluation(splits.y_test, estimator.predict_proba(x_test)[:, 1],
                                  threshold, out / name, splits.X_test)
        results.append({"run": name, **metrics})
        joblib.dump(estimator, out / name / "model.joblib")
        baseline_rows.append(dict(run_id=name, role="baseline", date_utc=started,
                                  author=author, model=name, split_seed=42,
                                  seed=42, training_seconds=elapsed,
                                  parameters=int(estimator.coef_.size + estimator.intercept_.size)
                                  if name == "logistic" else 0,
                                  threshold=threshold, train_loss=train_m["loss"],
                                  train_f1=train_m["f1"], val_loss=val_m["loss"],
                                  val_f1=val_m["f1"]))

    for row in finals:
        name = row["run_id"]
        model = keras.models.load_model(OUT / "runs" / name / "model.keras", compile=False)
        probabilities = predict(model, x_test)
        metrics = save_evaluation(splits.y_test, probabilities, row["threshold"],
                                  out / name, splits.X_test)
        results.append({"run": name, **metrics})
        if name == "final_seed_42":
            counts = error_review(splits, probabilities, row["threshold"], out / name)
            deploy = OUT / "model"
            deploy.mkdir(exist_ok=True)
            shutil.copy2(OUT / "runs" / name / "model.keras", deploy / "model.keras")
            shutil.copy2(OUT / "preprocessor.joblib", deploy / "preprocessor.joblib")
            write_json(deploy / "metadata.json", {
                "architecture": "mlp", "threshold": row["threshold"],
                "parameters": row["parameters"], "config": row["config"],
                "input_shape": [x_train.shape[1]],
            })

    write_json(out / "test_results.json", results)
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "per_class"} for r in results])
    table.to_csv(out / "test_results.csv", index=False)
    seed_table = table[table.run.str.startswith("final_seed_")].copy()
    metrics = ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "average_precision"]
    summary = {m: {"mean": float(seed_table[m].mean()),
                   "std": float(seed_table[m].std(ddof=1))} for m in metrics}
    write_json(out / "seed_summary.json", summary)
    log_path = OUT / "experiment_log.csv"
    log = pd.read_csv(log_path)
    log = log[log.role != "baseline"]
    pd.concat([log, pd.DataFrame(baseline_rows)], ignore_index=True).to_csv(log_path, index=False)
    benchmark(splits, pre, out)
    write_report(rows, finals, results, summary, counts, out)


def benchmark(splits, pre, out):
    from .milestone4_predict import load_predictor, predict_rows
    model, transformer, metadata = load_predictor(OUT / "model")
    # Time the public raw-row function, excluding one-time model loading.
    sample = splits.X_test.iloc[:1]
    predict_rows(sample, model, transformer, metadata)
    elapsed = []
    for i in range(20):
        sample = splits.X_test.iloc[i:i+1]
        start = perf_counter()
        predict_rows(sample, model, transformer, metadata)
        elapsed.append((perf_counter() - start) * 1000)
    size = (OUT / "model" / "model.keras").stat().st_size
    write_json(out / "inference_benchmark.json", {
        "samples": len(elapsed), "warmup_samples": 1,
        "mean_ms_per_sample": float(np.mean(elapsed)),
        "median_ms_per_sample": float(np.median(elapsed)),
        "model_bytes": size,
        "preprocessor_bytes": (OUT / "model" / "preprocessor.joblib").stat().st_size,
        "scope": "Raw row preprocessing and prediction; excludes loading; CPU, batch size 1",
    })


def write_report(rows, finals, results, summary, counts, out):
    selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    bench = json.loads((out / "inference_benchmark.json").read_text(encoding="utf-8"))
    lines = ["# Milestone 4 results", "",
             "## Protocol", "",
             "The fixed stratified split uses seed 42 (70/15/15). Preprocessing is fit on training only. "
             "The Week 13 project already evaluated this same holdout, so it is not a newly blinded test set. "
             "This study locks the configuration using validation F1, with validation PR-AUC as a tie-breaker. "
             "Thresholds maximize validation F1. Ablations are diagnostic and excluded from selection.",
             "", f"Selected tuning run: **{selection['selected_run']}**.", "",
             "## Validation experiments", "",
             "| Run | Role | Val F1 | Val PR-AUC | Epoch | Seconds |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['run_id']} | {r['role']} | {r['val_f1']:.3f} | "
                     f"{r['val_pr_auc']:.3f} | {r['best_epoch']} | {r['training_seconds']:.1f} |")
    lines += ["", "Each run has a history CSV and learning curves in its run directory. "
              "Loss includes L2 during training; the logged restored loss is unregularized binary cross-entropy.",
              "", "## Held-out test", "",
              "| Run | Accuracy | Macro F1 | Yes F1 | Precision | Recall | ROC-AUC |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        lines.append(f"| {r['run']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
                     f"{r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['roc_auc']:.3f} |")
    lines += ["", "Per-class precision, recall, F1, support, confusion matrices and ROC plots "
              "are in each evaluation directory. The positive class is yes.", "",
              "## Three-seed test results", "", "Sample standard deviation uses n-1.", "",
              "| Metric | Mean ± SD |", "| --- | ---: |"]
    for metric, value in summary.items():
        lines.append(f"| {metric} | {value['mean']:.4f} ± {value['std']:.4f} |")
    lines += ["", "## Error analysis", "",
              f"Seed 42 errors include {counts.get('false_positive', 0)} false positives and "
              f"{counts.get('false_negative', 0)} false negatives. "
              "The larger count is the most frequent confusion. "
              "Review the 24 selected examples and descriptive groups in "
              "evaluation/final_seed_42/review_examples.csv and failure_categories.csv. "
              "Categories flag observed attributes and do not establish causal explanations.",
              "", "## Inference", "",
              f"Mean raw-row inference: {bench['mean_ms_per_sample']:.2f} ms over 20 samples "
              f"after warm-up. Model: {bench['model_bytes']} bytes. "
              f"Preprocessor: {bench['preprocessor_bytes']} bytes. Model loading is excluded.",
              "", "The deployed model uses seed 42 by convention. No seed was chosen using test scores."]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
