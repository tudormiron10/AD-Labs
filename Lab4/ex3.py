import time
import warnings
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.ocsvm import OCSVM
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
DATASET_PATH = Path(__file__).parent / "shuttle.mat"
TEST_SIZE = 0.5
DEEP_SVDD_ARCHITECTURES = ([16, 8], [64, 32], [128, 64, 32], [256, 128, 64, 32])
DEEP_SVDD_EPOCHS = 20
DEEP_SVDD_BATCH_SIZE = 256

warnings.filterwarnings("ignore", message=".*pin_memory.*")


def load_shuttle_dataset() -> tuple[np.ndarray, np.ndarray]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")
    data = loadmat(DATASET_PATH)
    X = np.asarray(data["X"], dtype=float)
    y = np.asarray(data["y"]).ravel().astype(int)
    return X, y


def model_factories(
    contamination: float,
    n_features: int,
) -> dict[str, Callable[[], object]]:
    models: dict[str, Callable[[], object]] = {
        "OCSVM": lambda: OCSVM(contamination=contamination),
    }
    for hidden in DEEP_SVDD_ARCHITECTURES:
        models[f"DeepSVDD {hidden}"] = lambda hidden=hidden: DeepSVDD(
            n_features=n_features,
            hidden_neurons=hidden,
            contamination=contamination,
            epochs=DEEP_SVDD_EPOCHS,
            batch_size=DEEP_SVDD_BATCH_SIZE,
            random_state=RANDOM_STATE,
            verbose=0,
        )
    return models


def plot_results(results: dict[str, tuple[float, float]]) -> None:
    names = list(results)
    metrics = np.array([results[name] for name in names])

    positions = np.arange(len(names))
    width = 0.35
    figure, axes = plt.subplots(figsize=(11, 5))
    for offset, (label, column) in zip((-width / 2, width / 2), (("BA", 0), ("ROC AUC", 1))):
        bars = axes.bar(
            positions + offset,
            metrics[:, column],
            width,
            label=label,
        )
        axes.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    axes.set_xticks(positions, names, rotation=15)
    axes.set_ylabel("Test score")
    axes.set_title(f"OCSVM vs DeepSVDD architectures ({TEST_SIZE:.0%} test)")
    axes.legend(loc="upper right")
    axes.set_ylim(0, 1.2)
    axes.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("ex3.png"), dpi=150)
    plt.close(figure)


def main() -> None:
    X, y = load_shuttle_dataset()
    print(f"shuttle: X {X.shape}, outlier rate {y.mean():.4f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_test = standardizer(X_train, X_test)
    contamination = float(y_train.mean())

    results = {}
    for name, factory in model_factories(contamination, X.shape[1]).items():
        start = time.perf_counter()
        model = factory()
        model.fit(X_train)
        balanced_accuracy = balanced_accuracy_score(y_test, model.predict(X_test))
        roc_auc = roc_auc_score(y_test, model.decision_function(X_test))
        results[name] = (balanced_accuracy, roc_auc)
        print(
            f"{name:<30} ({time.perf_counter() - start:6.1f}s): "
            f"BA={balanced_accuracy:.4f} ROC AUC={roc_auc:.4f}"
        )
    plot_results(results)


if __name__ == "__main__":
    main()
