import warnings
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.ocsvm import OCSVM
from pyod.utils.data import generate_data
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


RANDOM_STATE = 42
CONTAMINATION = 0.15
N_TRAIN = 300
N_TEST = 200
N_FEATURES = 3

ModelFactory = Callable[[], object]

warnings.filterwarnings("ignore", message=".*pin_memory.*")


def model_factories() -> dict[str, tuple[ModelFactory, str]]:
    return {
        "OCSVM linear": (
            lambda: OCSVM(kernel="linear", contamination=CONTAMINATION),
            "ex1_ocsvm_linear.png",
        ),
        "OCSVM rbf": (
            lambda: OCSVM(kernel="rbf", contamination=CONTAMINATION),
            "ex1_ocsvm_rbf.png",
        ),
        "DeepSVDD": (
            lambda: DeepSVDD(
                n_features=N_FEATURES,
                contamination=CONTAMINATION,
                random_state=RANDOM_STATE,
                verbose=0,
            ),
            "ex1_deepsvdd.png",
        ),
    }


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
        alpha=0.6,
        s=14,
    )
    axes_item.scatter(
        *X[labels == 1].T,
        color="tab:red",
        label="Outlier",
        marker="x",
        s=24,
    )
    axes_item.set_title(title)
    axes_item.set_xlabel("Feature 1")
    axes_item.set_ylabel("Feature 2")
    axes_item.set_zlabel("Feature 3")


def main() -> None:
    X_train, X_test, y_train, y_test = generate_data(
        n_train=N_TRAIN,
        n_test=N_TEST,
        n_features=N_FEATURES,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
    )

    for name, (factory, output_name) in model_factories().items():
        model = factory()
        model.fit(X_train)
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        balanced_accuracy = balanced_accuracy_score(y_test, test_predictions)
        roc_auc = roc_auc_score(y_test, model.decision_function(X_test))

        plots = (
            (X_train, y_train, "Training ground truth"),
            (X_train, train_predictions, "Training prediction"),
            (X_test, y_test, "Test ground truth"),
            (X_test, test_predictions, "Test prediction"),
        )
        figure = plt.figure(figsize=(12, 10))
        
        for index, (data, labels, title) in enumerate(plots, start=1):
            axes_item = figure.add_subplot(2, 2, index, projection="3d")
            plot_labels(axes_item, data, labels, title)
        figure.axes[0].legend()
        figure.suptitle(
            f"{name}: test BA = {balanced_accuracy:.3f}, ROC AUC = {roc_auc:.3f}"
        )
        figure.tight_layout()
        figure.savefig(Path(__file__).with_name(output_name), dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
