import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


RANDOM_STATE = 42
DATASET_PATH = Path(__file__).parent / "shuttle.mat"
TEST_SIZE = 0.5
ENCODER_UNITS = (8, 5, 3)
DECODER_UNITS = (5, 8, 9)
EPOCHS = 100
BATCH_SIZE = 1024


def load_shuttle_dataset() -> tuple[np.ndarray, np.ndarray]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")
    data = loadmat(DATASET_PATH)
    X = np.asarray(data["X"], dtype="float32")
    y = np.asarray(data["y"]).ravel().astype(int)
    return X, y


class Autoencoder(keras.Model):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = keras.Sequential(
            [keras.layers.Dense(units, activation="relu") for units in ENCODER_UNITS]
        )
        self.decoder = keras.Sequential(
            [keras.layers.Dense(units, activation="relu") for units in DECODER_UNITS[:-1]]
            + [keras.layers.Dense(DECODER_UNITS[-1], activation="sigmoid")]
        )

    def call(self, inputs):
        return self.decoder(self.encoder(inputs))


def reconstruction_errors(model: keras.Model, X: np.ndarray) -> np.ndarray:
    reconstructed = model.predict(X, batch_size=BATCH_SIZE, verbose=0)
    return np.mean((X - reconstructed) ** 2, axis=1)


def main() -> None:
    keras.utils.set_random_seed(RANDOM_STATE)

    X, y = load_shuttle_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")
    contamination = float(y.mean())

    model = Autoencoder()
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(
        X_train,
        X_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, X_test),
        verbose=0,
    )

    train_errors = reconstruction_errors(model, X_train)
    test_errors = reconstruction_errors(model, X_test)
    threshold = np.quantile(train_errors, 1 - contamination)
    train_balanced_accuracy = balanced_accuracy_score(
        y_train, (train_errors > threshold).astype(int)
    )
    test_balanced_accuracy = balanced_accuracy_score(
        y_test, (test_errors > threshold).astype(int)
    )

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    loss_axes, results_axes = axes
    epochs = np.arange(1, EPOCHS + 1)
    loss_axes.plot(epochs, history.history["loss"], label="Training loss")
    loss_axes.plot(epochs, history.history["val_loss"], label="Validation loss")
    loss_axes.set_xlabel("Epoch")
    loss_axes.set_ylabel("MSE")
    loss_axes.set_yscale("log")
    loss_axes.set_title("Autoencoder loss")
    loss_axes.legend()
    loss_axes.grid(alpha=0.25)

    results_axes.axis("off")
    results_axes.set_title("Evaluation results")
    results_axes.text(
        0.05,
        0.9,
        (
            f"Encoder units: {list(ENCODER_UNITS)}\n"
            f"Decoder units: {list(DECODER_UNITS)}\n"
            f"Epochs: {EPOCHS}, batch size: {BATCH_SIZE}\n\n"
            f"Contamination: {contamination:.4f}\n"
            f"Threshold: {threshold:.6f}\n\n"
            f"Train balanced accuracy: {train_balanced_accuracy:.4f}\n"
            f"Test balanced accuracy: {test_balanced_accuracy:.4f}"
        ),
        va="top",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("ex3.png"), dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
