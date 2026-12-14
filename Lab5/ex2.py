from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyod.models.kpca import KPCA
from pyod.models.pca import PCA
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
DATASET_PATH = Path(__file__).parent / "shuttle.mat"
TEST_SIZE = 0.6
KPCA_SUBSET_SIZE = 2000


def load_shuttle_dataset() -> tuple[np.ndarray, np.ndarray]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")
    data = loadmat(DATASET_PATH)
    X = np.asarray(data["X"], dtype=float)
    y = np.asarray(data["y"]).ravel().astype(int)
    return X, y


def model_factories(contamination: float) -> dict[str, Callable[[], object]]:
    return {
        "PCA": lambda: PCA(
            contamination=contamination,
            random_state=RANDOM_STATE,
        ),
        "KPCA": lambda: KPCA(
            contamination=contamination,
            sampling=True,
            subset_size=KPCA_SUBSET_SIZE,
            random_state=RANDOM_STATE,
        ),
    }


def main() -> None:
    X, y = load_shuttle_dataset()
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
    variances = None
    for name, factory in model_factories(contamination).items():
        model = factory()
        model.fit(X_train)
        if name == "PCA":
            variances = model.explained_variance_

        train_scores = model.decision_function(X_train)
        threshold = np.quantile(train_scores, 1 - contamination)
        results[name] = (
            balanced_accuracy_score(y_train, (train_scores > threshold).astype(int)),
            balanced_accuracy_score(
                y_test, (model.decision_function(X_test) > threshold).astype(int)
            ),
        )

    ratios = variances / variances.sum()
    components = np.arange(1, len(variances) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    variance_axes, results_axes = axes
    bars = variance_axes.bar(
        components,
        ratios,
        color="tab:blue",
        alpha=0.7,
        label="Individual explained variance",
    )
    variance_axes.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    variance_axes.step(
        components,
        np.cumsum(ratios),
        where="mid",
        color="tab:red",
        label="Cumulative explained variance",
    )
    variance_axes.set_xticks(components)
    variance_axes.set_xlabel("Principal component")
    variance_axes.set_ylabel("Explained variance ratio")
    variance_axes.set_title("PCA explained variance (shuttle train set)")
    variance_axes.set_ylim(0, 1.1)
    variance_axes.legend(loc="center right")
    variance_axes.grid(alpha=0.25)

    results_axes.axis("off")
    results_axes.set_title("Evaluation results")
    results_axes.text(
        0.05,
        0.92,
        (
            f"Train contamination: {contamination:.4f}\n"
            f"Test size: {TEST_SIZE:.0%}\n"
            f"KPCA subset size: {KPCA_SUBSET_SIZE}"
        ),
        va="top",
        fontsize=11,
    )
    results_axes.table(
        cellText=[
            [name, f"{train_metric:.4f}", f"{test_metric:.4f}"]
            for name, (train_metric, test_metric) in results.items()
        ],
        colLabels=["Model", "Train BA", "Test BA"],
        cellLoc="center",
        bbox=[0.05, 0.35, 0.9, 0.3],
    )
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("ex2.png"), dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
