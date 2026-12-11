"""Load the saved pipeline and score raw customer records."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from tensorflow import keras

from src.data import model_inputs, prepare_features


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def load_predictor(model_dir=None):
    if model_dir is None:
        pointer = json.loads((MODELS_DIR / "best_model.json").read_text(encoding="utf-8"))
        model_dir = MODELS_DIR / pointer["run"]
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    preprocessor = joblib.load(model_dir / "preprocessor.joblib")
    model = keras.models.load_model(model_dir / "model.keras", compile=False)
    return model, preprocessor, metadata


def predict_rows(raw_rows, model, preprocessor, metadata):
    """Return the sigmoid score and class for every input row in order."""
    features = prepare_features(raw_rows)
    encoded = preprocessor.transform(features)
    inputs = model_inputs(encoded, preprocessor, metadata["architecture"])
    scores = model.predict(inputs, verbose=0).reshape(-1)
    threshold = metadata["threshold"]
    return pd.DataFrame(
        {
            "subscription_score": scores,
            "prediction": ["yes" if score >= threshold else "no" for score in scores],
        },
        index=raw_rows.index,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="CSV of raw bank marketing features")
    parser.add_argument("--model-dir", type=Path, help="Use this run instead of the selected run")
    args = parser.parse_args()
    try:
        raw_rows = pd.read_csv(args.input_csv, sep=None, engine="python")
        if raw_rows.empty:
            raise ValueError("The input CSV needs at least one customer row.")
        predictions = predict_rows(raw_rows, *load_predictor(args.model_dir))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(predictions.to_csv(index=False, float_format="%.6f", lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
