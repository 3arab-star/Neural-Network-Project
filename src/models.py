"""Keras classifiers for predicting a term deposit subscription."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from tensorflow import keras
from tensorflow.keras import layers


def build_baselines():
    """Compare against the majority class and a linear classifier."""
    return (
        ("dummy", DummyClassifier(strategy="most_frequent")),
        ("logistic", LogisticRegression(max_iter=500)),
    )


def build_model(architecture: str, input_shape: tuple[int, ...]) -> keras.Model:
    """Build an uncompiled classifier that outputs the score for `yes`."""
    if architecture == "mlp":
        # The MLP reads one flat vector of the encoded customer fields.
        feature_layers = [layers.Dense(32, activation="relu", name="mlp_features")]
    elif architecture == "cnn":
        # The convolution scans adjacent pairs of feature groups.
        feature_layers = [
            layers.Conv1D(16, kernel_size=2, activation="relu", name="group_conv"),
            layers.Flatten(),
        ]
    elif architecture == "rnn":
        # The recurrent layer reads the three groups in the same fixed order.
        feature_layers = [layers.SimpleRNN(24, name="group_rnn")]
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}. Use mlp, cnn, or rnn.")

    return keras.Sequential(
        [
            keras.Input(shape=input_shape),
            *feature_layers,
            layers.Dropout(0.15),
            layers.Dense(16, activation="relu", name="hidden"),
            layers.Dense(1, activation="sigmoid", name="subscription"),
        ],
        name=architecture,
    )
