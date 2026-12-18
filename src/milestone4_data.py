"""Resolve the dataset for the Milestone 4 study."""

from pathlib import Path

from .data import load_splits as load_original_splits

DATA = Path(__file__).resolve().parents[1] / "data"


def load_splits(seed=42):
    """Use the downloaded file or the copy included in the repository."""
    raw = DATA / "raw" / "bank-full.csv"
    return load_original_splits(seed, raw if raw.is_file() else DATA / "bank-full.csv")
