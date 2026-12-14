import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


RANDOM_STATE = 42
NOISE_FACTOR = 0.35
EPOCHS = 10
BATCH_SIZE = 64
N_IMAGES = 5


class ConvAutoencoder(keras.Model):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = keras.Sequential(
            [
                keras.layers.Conv2D(8, (3, 3), activation="relu", strides=2, padding="same"),
                keras.layers.Conv2D(4, (3, 3), activation="relu", strides=2, padding="same"),
            ]
        )
        self.decoder = keras.Sequential(
            [
                keras.layers.Conv2DTranspose(
                    4, (3, 3), activation="relu", strides=2, padding="same"
                ),
                keras.layers.Conv2DTranspose(
                    8, (3, 3), activation="relu", strides=2, padding="same"
                ),
                keras.layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same"),
            ]
        )

    def call(self, inputs):
        return self.decoder(self.encoder(inputs))


def load_mnist() -> tuple[np.ndarray, np.ndarray]:
    (X_train, _), (X_test, _) = keras.datasets.mnist.load_data()
    X_train = (X_train.astype("float32") / 255.0)[..., np.newaxis]
    X_test = (X_test.astype("float32") / 255.0)[..., np.newaxis]
    return X_train, X_test


def add_noise(images: np.ndarray) -> np.ndarray:
    noisy = images + NOISE_FACTOR * tf.random.normal(shape=images.shape)
    return tf.clip_by_value(noisy, 0.0, 1.0).numpy()


def reconstruction_errors(model: keras.Model, images: np.ndarray) -> np.ndarray:
    reconstructed = model.predict(images, batch_size=BATCH_SIZE, verbose=0)
    return np.mean((images - reconstructed) ** 2, axis=(1, 2, 3))


def train_and_evaluate(
    name: str,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    validation_data: tuple[np.ndarray, np.ndarray],
    X_train: np.ndarray,
    X_test: np.ndarray,
    X_test_noisy: np.ndarray,
    output_name: str,
) -> None:
    keras.utils.set_random_seed(RANDOM_STATE)
    model = ConvAutoencoder()
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        train_inputs,
        train_targets,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=validation_data,
        verbose=0,
    )

    train_errors = reconstruction_errors(model, X_train)
    threshold = train_errors.mean() + train_errors.std()
    clean_predictions = reconstruction_errors(model, X_test) > threshold
    noisy_predictions = reconstruction_errors(model, X_test_noisy) > threshold

    clean_accuracy = np.mean(~clean_predictions)
    noisy_accuracy = np.mean(noisy_predictions)

    images = X_test[:N_IMAGES]
    noisy_images = X_test_noisy[:N_IMAGES]
    rows = (
        (images, "Original"),
        (noisy_images, "Noisy"),
        (model.predict(images, verbose=0), "Reconstructed original"),
        (model.predict(noisy_images, verbose=0), "Reconstructed noisy"),
    )
    figure, axes = plt.subplots(len(rows), N_IMAGES, figsize=(2.2 * N_IMAGES, 9.5))
    for row, (row_images, title) in enumerate(rows):
        for column in range(N_IMAGES):
            axes_item = axes[row, column]
            axes_item.imshow(row_images[column, ..., 0], cmap="gray", vmin=0, vmax=1)
            axes_item.set_xticks([])
            axes_item.set_yticks([])
        axes[row, 0].set_ylabel(title, fontsize=10)
    figure.suptitle(
        f"{name}: clean acc = {clean_accuracy:.3f}, noisy acc = {noisy_accuracy:.3f}"
    )
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name(output_name), dpi=150)
    plt.close(figure)


def main() -> None:
    keras.utils.set_random_seed(RANDOM_STATE)

    X_train, X_test = load_mnist()
    X_train_noisy = add_noise(X_train)
    X_test_noisy = add_noise(X_test)

    train_and_evaluate(
        "Convolutional autoencoder",
        X_train,
        X_train,
        (X_test, X_test),
        X_train,
        X_test,
        X_test_noisy,
        "ex4.png",
    )
    train_and_evaluate(
        "Denoising autoencoder",
        X_train_noisy,
        X_train,
        (X_test_noisy, X_test),
        X_train,
        X_test,
        X_test_noisy,
        "ex4_denoising.png",
    )


if __name__ == "__main__":
    main()
