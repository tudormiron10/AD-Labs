from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RANDOM_STATE = 42
N_SAMPLES = 500
MEAN = np.array([5.0, 10.0, 2.0])
COVARIANCE = np.array([[3.0, 2.0, 2.0], [2.0, 10.0, 1.0], [2.0, 1.0, 2.0]])
CONTAMINATION = 0.1


def pca(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = X - X.mean(axis=0)
    covariance = centered.T @ centered / len(X)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    return centered, eigenvalues[order], eigenvectors[:, order]


def threshold_labels(scores: np.ndarray) -> np.ndarray:
    threshold = np.quantile(scores, 1 - CONTAMINATION)
    return (scores > threshold).astype(int)


def plot_labels(
    axes_item: plt.Axes,
    X: np.ndarray,
    labels: np.ndarray,
    title: str,
) -> None:
    axes_item.scatter(
        *X[labels == 0].T,
        color="tab:blue",
        label="Inlier",
        alpha=0.5,
        s=12,
    )
    axes_item.scatter(
        *X[labels == 1].T,
        color="tab:red",
        label="Outlier",
        marker="x",
        s=24,
    )
    axes_item.set_title(title)
    axes_item.set_xlabel("x1")
    axes_item.set_ylabel("x2")
    axes_item.set_zlabel("x3")


def plot_variance(eigenvalues: np.ndarray) -> None:
    ratios = eigenvalues / eigenvalues.sum()
    components = np.arange(1, len(eigenvalues) + 1)

    figure, axes = plt.subplots(figsize=(7, 5))
    bars = axes.bar(
        components,
        ratios,
        color="tab:blue",
        alpha=0.7,
        label="Individual explained variance",
    )
    axes.bar_label(bars, fmt="%.3f", padding=3)
    axes.step(
        components,
        np.cumsum(ratios),
        where="mid",
        color="tab:red",
        label="Cumulative explained variance",
    )
    axes.set_xticks(components)
    axes.set_xlabel("Principal component")
    axes.set_ylabel("Explained variance ratio")
    axes.set_ylim(0, 1.1)
    axes.legend(loc="center right")
    axes.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("ex1_variance.png"), dpi=150)
    plt.close(figure)


def main() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.multivariate_normal(MEAN, COVARIANCE, size=N_SAMPLES)

    figure = plt.figure(figsize=(6, 6))
    axes_item = figure.add_subplot(projection="3d")
    axes_item.scatter(*X.T, color="tab:blue", alpha=0.5, s=12)
    axes_item.set_title("Generated data")
    axes_item.set_xlabel("x1")
    axes_item.set_ylabel("x2")
    axes_item.set_zlabel("x3")
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("ex1_data.png"), dpi=150)
    plt.close(figure)

    centered, eigenvalues, eigenvectors = pca(X)
    plot_variance(eigenvalues)

    projected = centered @ eigenvectors
    deviations = np.abs(projected - projected.mean(axis=0))
    normalized = projected / np.sqrt(eigenvalues)
    distances = np.sum((normalized - normalized.mean(axis=0)) ** 2, axis=1)

    cases = (
        (threshold_labels(deviations[:, 2]), "Deviation on PC3"),
        (threshold_labels(deviations[:, 1]), "Deviation on PC2"),
        (threshold_labels(distances), "Normalized distance (all PCs)"),
    )
    figure = plt.figure(figsize=(18, 6))
    for index, (labels, title) in enumerate(cases, start=1):
        axes_item = figure.add_subplot(1, len(cases), index, projection="3d")
        plot_labels(axes_item, X, labels, title)

    figure.axes[0].legend()
    figure.suptitle(f"PCA outliers (contamination = {CONTAMINATION})")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(Path(__file__).with_name("ex1_outliers.png"), dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
