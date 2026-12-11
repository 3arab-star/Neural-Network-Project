"""Run the Week 13 experiments with one shared data split."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from tensorflow import keras

from .data import build_preprocessor, load_splits, model_inputs
from .evaluate import choose_threshold, plt, save_evaluation
from .models import build_baselines, build_model

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
MODELS = ROOT / "models"
SPLIT_SEED = 42


def save_learning_curves(history, output_dir, title, best_epoch):
    history.to_csv(output_dir / "history.csv", index_label="epoch")
    fig, (loss_plot, pr_plot) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, metric, label in [
        (loss_plot, "loss", "Binary cross-entropy"),
        (pr_plot, "pr_auc", "PR-AUC"),
    ]:
        ax.plot(history.index, history[metric], color="#2454A6", label="Training")
        ax.plot(history.index, history[f"val_{metric}"], color="#BD561B", label="Validation")
        ax.axvline(best_epoch, color="#626873", linestyle=":", label="Restored epoch")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
        ax.grid(alpha=0.2)
    pr_plot.legend(loc="best")
    fig.suptitle(f"{title.upper()} learning curves")
    fig.savefig(output_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def evaluate_run(run, splits, validation_scores, test_scores, threshold=None):
    if threshold is None:
        threshold = choose_threshold(splits.y_val, validation_scores)
    test = save_evaluation(
        splits.y_test, test_scores, threshold, EXPERIMENTS / run, splits.X_test
    )
    return {
        "threshold": threshold,
        "val_f1": f1_score(splits.y_val, validation_scores >= threshold, zero_division=0),
        "val_average_precision": average_precision_score(splits.y_val, validation_scores),
        **{f"test_{name}": test[name] for name in (
            "f1", "precision", "recall", "accuracy", "roc_auc", "average_precision"
        )},
    }


def train_baseline(run, classifier, splits, encoded):
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    train, validation, test = encoded
    start = perf_counter()
    classifier.fit(train, splits.y_train)
    elapsed = perf_counter() - start
    return {
        "run": run,
        "kind": "baseline",
        "architecture": run,
        "split_seed": SPLIT_SEED,
        "train_seconds": round(elapsed, 3),
        **evaluate_run(
            run, splits,
            classifier.predict_proba(validation)[:, 1],
            classifier.predict_proba(test)[:, 1],
            threshold=0.5 if run == "dummy" else None,
        ),
        "started_at_utc": started,
    }


def train_neural(config_path, splits, preprocessor, encoded):
    run = config_path.stem
    config = json.loads(config_path.read_text(encoding="utf-8"))
    architecture = config["architecture"]
    keras.backend.clear_session()
    keras.utils.set_random_seed(config["seed"])

    train, validation, test = [
        model_inputs(x, preprocessor, architecture) for x in encoded
    ]
    model = build_model(architecture, train.shape[1:])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    model.summary()
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_pr_auc",
        mode="max",
        patience=config["patience"],
        restore_best_weights=True,
    )
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    start = perf_counter()
    fit = model.fit(
        train, splits.y_train.to_numpy(),
        validation_data=(validation, splits.y_val.to_numpy()),
        epochs=config["max_epochs"],
        batch_size=config["batch_size"],
        callbacks=[early_stopping],
        verbose=2,
    )
    elapsed = perf_counter() - start
    history = pd.DataFrame(fit.history)
    history.index += 1
    best_epoch = int(history["val_pr_auc"].idxmax())
    parameters = model.count_params()

    validation_scores = model.predict(validation, verbose=0, batch_size=256).ravel()
    test_scores = model.predict(test, verbose=0, batch_size=256).ravel()
    metrics = evaluate_run(run, splits, validation_scores, test_scores)
    experiment = EXPERIMENTS / run
    save_learning_curves(history, experiment, architecture, best_epoch)

    model_dir = MODELS / run
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / "model.keras")
    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    metadata = {
        "architecture": architecture,
        "threshold": metrics["threshold"],
        "input_shape": list(train.shape[1:]),
        "parameters": parameters,
        "config": config,
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "run": run,
        "kind": "neural",
        "architecture": architecture,
        "split_seed": SPLIT_SEED,
        "seed": config["seed"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "epochs": len(history),
        "best_epoch": best_epoch,
        "parameters": parameters,
        "train_seconds": round(elapsed, 3),
        **metrics,
        "started_at_utc": started,
    }


def main():
    splits = load_splits(SPLIT_SEED)
    preprocessor = build_preprocessor()
    encoded = (
        preprocessor.fit_transform(splits.X_train),
        preprocessor.transform(splits.X_val),
        preprocessor.transform(splits.X_test),
    )
    print(f"Train / validation / test rows: {len(encoded[0]):,} / "
          f"{len(encoded[1]):,} / {len(encoded[2]):,}")
    rows = [
        train_baseline(run, classifier, splits, encoded)
        for run, classifier in build_baselines()
    ]
    for run in ("mlp", "cnn", "rnn"):
        rows.append(train_neural(ROOT / "configs" / f"{run}.json", splits, preprocessor, encoded))

    fields = (
        "run", "kind", "architecture", "split_seed", "seed", "learning_rate", "batch_size",
        "epochs", "best_epoch", "parameters", "train_seconds", "threshold", "val_f1",
        "val_average_precision", "test_f1", "test_precision", "test_recall", "test_accuracy",
        "test_roc_auc", "test_average_precision", "started_at_utc",
    )
    pending_log = EXPERIMENTS / "experiment_log.tmp"
    with pending_log.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending_log.replace(EXPERIMENTS / "experiment_log.csv")

    best = max((row for row in rows if row["kind"] == "neural"), key=lambda row: row["val_f1"])
    (MODELS / "best_model.json").write_text(
        json.dumps({"run": best["run"]}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selected {best['run'].upper()} (validation F1 {best['val_f1']:.3f}, "
          f"test F1 {best['test_f1']:.3f}).")
    print(f"Experiment log: {EXPERIMENTS / 'experiment_log.csv'}")


if __name__ == "__main__":
    main()
