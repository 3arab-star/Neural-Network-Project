"""Run the controlled Milestone 4 study and evaluate only after selection."""

import os

# Keep CPU runs practical on machines with limited thread resources.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from .data import build_preprocessor
from .milestone4_data import load_splits
from .evaluate import choose_threshold, plt, save_evaluation
from .models import build_baselines

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "milestone4"
REFERENCE = dict(learning_rate=0.001, batch_size=256, optimizer="adam",
                 depth=2, dropout=0.15, activation="relu", class_weights=False,
                 l2=0.0001, seed=42, max_epochs=20, patience=4)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plan():
    """Each tuning or ablation run changes exactly one reference factor."""
    yield "reference", "reference", REFERENCE.copy()
    for factor, values in {
        "learning_rate": [0.0003, 0.003], "batch_size": [128, 512],
        "optimizer": ["rmsprop", "sgd"], "depth": [1, 3],
    }.items():
        for value in values:
            yield f"tune_{factor}_{value}", "tuning", {**REFERENCE, factor: value}
    for factor, values in {
        "dropout": [0.0], "activation": ["tanh", "sigmoid"],
        "class_weights": [True], "l2": [0.0],
    }.items():
        for value in values:
            yield f"ablate_{factor}_{value}", "ablation", {**REFERENCE, factor: value}


def build_network(width, config):
    layers = [keras.Input(shape=(width,))]
    regularizer = keras.regularizers.l2(config["l2"]) if config["l2"] else None
    for i in range(config["depth"]):
        layers.append(keras.layers.Dense(
            32 if i == 0 else 16, activation=config["activation"],
            kernel_regularizer=regularizer,
        ))
        if i == 0:
            layers.append(keras.layers.Dropout(config["dropout"]))
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    model = keras.Sequential(layers, name="mlp")
    optimizer = {
        "adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop,
        "sgd": keras.optimizers.SGD,
    }[config["optimizer"]](learning_rate=config["learning_rate"])
    model.compile(optimizer=optimizer, loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
    return model


def scores(model, x):
    return model.predict(x, batch_size=256, verbose=0).reshape(-1)


def validation_metrics(y, probabilities, threshold):
    return {"loss": float(log_loss(y, probabilities, labels=[0, 1])),
            "f1": float(f1_score(y, probabilities >= threshold, zero_division=0))}


def plot_history(history, directory, name, best_epoch):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, metric in zip(axes, ("loss", "pr_auc")):
        ax.plot(history.index, history[metric], label="Training")
        ax.plot(history.index, history["val_" + metric], label="Validation")
        ax.axvline(best_epoch, linestyle=":", color="gray", label="Restored epoch")
        ax.set(xlabel="Epoch", ylabel=metric, title=metric)
        ax.grid(alpha=0.2)
    axes[1].legend()
    fig.suptitle(name)
    fig.savefig(directory / "learning_curves.png", dpi=140)
    plt.close(fig)


def train_run(name, role, config, x_train, x_val, y_train, y_val, author):
    directory = OUT / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if previous["config"] != config or previous["author"] != author:
            raise ValueError(f"Existing run {name} has different settings. Use --fresh.")
        if not (directory / "model.keras").exists():
            raise ValueError(f"Missing model for {name}. Use --fresh.")
        print(f"Reusing {name}", flush=True)
        return previous
    keras.backend.clear_session()
    keras.utils.set_random_seed(config["seed"])
    model = build_network(x_train.shape[1], config)
    weights = None
    if config["class_weights"]:
        values = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
        weights = {i: float(v) for i, v in enumerate(values)}
    callback = keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=config["patience"],
        restore_best_weights=True,
    )
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"Training {name}", flush=True)
    start = perf_counter()
    fit = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                    epochs=config["max_epochs"], batch_size=config["batch_size"],
                    class_weight=weights, callbacks=[callback], verbose=0)
    elapsed = perf_counter() - start
    history = pd.DataFrame(fit.history)
    history.index = np.arange(1, len(history) + 1)
    best_epoch = int(history["val_pr_auc"].idxmax())
    train_p, val_p = scores(model, x_train), scores(model, x_val)
    threshold = choose_threshold(y_val, val_p)
    train_metrics = validation_metrics(y_train, train_p, threshold)
    val_metrics = validation_metrics(y_val, val_p, threshold)
    result = {
        "run_id": name, "role": role, "date_utc": started, "author": author,
        "model": "mlp", "split_seed": 42, "config": config,
        "training_seconds": elapsed, "parameters": int(model.count_params()),
        "epochs": len(history), "best_epoch": best_epoch, "threshold": threshold,
        "train_loss": train_metrics["loss"], "train_f1": train_metrics["f1"],
        "val_loss": val_metrics["loss"], "val_f1": val_metrics["f1"],
        "val_pr_auc": float(history.loc[best_epoch, "val_pr_auc"]),
        "train_pr_auc": float(history.loc[best_epoch, "pr_auc"]),
    }
    model.save(directory / "model.keras")
    history.to_csv(directory / "history.csv", index_label="epoch")
    plot_history(history, directory, name, best_epoch)
    write_json(result_path, result)
    return result


def log_table(rows):
    flat = [{**{k: v for k, v in row.items() if k != "config"}, **row["config"]}
            for row in rows]
    pd.DataFrame(flat).to_csv(OUT / "experiment_log.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default="Project team")
    parser.add_argument("--fresh", action="store_true",
                        help="Retrain and overwrite named runs in milestone4/")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    splits = load_splits(42)
    pre = build_preprocessor()
    x_train = np.asarray(pre.fit_transform(splits.X_train), dtype=np.float32)
    x_val = np.asarray(pre.transform(splits.X_val), dtype=np.float32)
    y_train, y_val = splits.y_train.to_numpy(), splits.y_val.to_numpy()
    joblib.dump(pre, OUT / "preprocessor.joblib")
    rows = []

    def run(name, role, config):
        if args.fresh:
            # Ignore the previous result; the new run replaces its artifacts.
            path = OUT / "runs" / name / "result.json"
            if path.exists():
                path.unlink()
        row = train_run(name, role, config, x_train, x_val, y_train, y_val, args.author)
        rows.append(row)
        log_table(rows)
        return row

    for name, role, config in plan():
        write_json(OUT / "configs" / f"{name}.json", {"role": role, **config})
        run(name, role, config)
    candidates = [r for r in rows if r["role"] in ("reference", "tuning")]
    best = max(candidates, key=lambda r: (r["val_f1"], r["val_pr_auc"]))
    write_json(OUT / "selection.json", {
        "selected_run": best["run_id"], "config": best["config"],
        "selection_rule": "Highest validation F1, then validation PR-AUC; tuning runs only",
    })
    finals = []
    for seed in (42, 123, 2026):
        name = f"final_seed_{seed}"
        config = {**best["config"], "seed": seed}
        write_json(OUT / "configs" / f"{name}.json", {"role": "final_seed", **config})
        finals.append(run(name, "final_seed", config))
    # Test data is transformed and scored only after all choices are fixed.
    from .milestone4_report import evaluate_study
    evaluate_study(splits, pre, x_train, x_val, rows, finals, args.author)


if __name__ == "__main__":
    main()
