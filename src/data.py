"""Load bank records and prepare the same features for training and prediction."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "bank-full.csv"
TARGET_COLUMN = "y"
FEATURE_GROUPS = {
    "profile": (
        ["age"],
        ["job", "marital", "education"],
    ),
    "finances": (
        ["balance"],
        ["default", "housing", "loan"],
    ),
    "campaign": (
        ["day", "campaign", "pdays", "previous"],
        ["contact", "month", "poutcome"],
    ),
}
NUMERIC_FEATURES = [feature for numbers, _ in FEATURE_GROUPS.values() for feature in numbers]
CATEGORICAL_FEATURES = [feature for _, categories in FEATURE_GROUPS.values() for feature in categories]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the official semicolon CSV or a comma-separated copy."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run: python data/download.py")
    with path.open(encoding="utf-8-sig") as source:
        separator = ";" if ";" in source.readline() else ","
    frame = pd.read_csv(path, sep=separator)
    return frame.drop_duplicates()


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select fields available when the call starts and normalize their types."""
    if "day" not in frame.columns:
        frame = frame.rename(columns={"day_of_week": "day"})
    missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing input fields: {', '.join(missing)}")

    features = frame[FEATURE_COLUMNS].copy()
    for name in NUMERIC_FEATURES:
        try:
            number = pd.to_numeric(features[name].replace("", np.nan))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Input field '{name}' must contain numbers or be blank.") from exc
        if np.isinf(number).any():
            raise ValueError(f"Input field '{name}' must contain finite numbers.")
        features[name] = number.astype(np.float64)

    for name in CATEGORICAL_FEATURES:
        values = features[name].astype("string").str.strip().str.lower()
        features[name] = values.fillna("").astype(object).replace("", np.nan)
    return features


def split_data(frame: pd.DataFrame, seed: int = 42) -> DataSplits:
    """Create a stratified 70/15/15 split while preserving the original row IDs."""
    features = prepare_features(frame)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}'.")
    labels = frame[TARGET_COLUMN].astype("string").str.strip().str.lower()
    target = labels.map({"no": 0, "yes": 1})
    if target.isna().any() or target.nunique() != 2:
        raise ValueError("Target y must contain both 'no' and 'yes' with no blanks.")
    target = target.astype(np.int32)

    X_rest, X_test, y_rest, y_test = train_test_split(
        features, target, test_size=0.15, stratify=target, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.15 / 0.85, stratify=y_rest, random_state=seed
    )
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


def load_splits(seed: int = 42, path: str | Path = DATA_PATH) -> DataSplits:
    return split_data(load_data(path), seed)


def build_preprocessor() -> ColumnTransformer:
    """Create a transformer to fit on X_train, then reuse on every other split."""
    groups = []
    for name, (numbers, categories) in FEATURE_GROUPS.items():
        numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        categorical = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
        group = ColumnTransformer([
            ("numeric", numeric, numbers),
            ("categorical", categorical, categories),
        ])
        groups.append((name, group, numbers + categories))
    return ColumnTransformer(groups)


def model_inputs(
    encoded: np.ndarray, preprocessor: ColumnTransformer, architecture: str
) -> np.ndarray:
    """Keep a flat MLP input or pad each of the three rows for the CNN and RNN."""
    encoded = np.asarray(encoded, dtype=np.float32)
    if architecture == "mlp":
        return encoded
    if architecture not in ("cnn", "rnn"):
        raise ValueError(f"Unknown model architecture: {architecture}")

    groups = [encoded[:, preprocessor.output_indices_[name]] for name in FEATURE_GROUPS]
    max_width = max(group.shape[1] for group in groups)
    inputs = np.zeros((len(encoded), len(groups), max_width), dtype=np.float32)
    for index, group in enumerate(groups):
        inputs[:, index, :group.shape[1]] = group
    return inputs
