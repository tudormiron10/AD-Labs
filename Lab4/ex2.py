from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


RANDOM_STATE = 42
DATASET_PATH = Path(__file__).parent / "cardio.mat"
TRAIN_SIZE = 0.4
N_FOLDS = 5
GAMMAS = ("scale", "auto", 0.001, 0.01, 0.1, 1.0)
NUS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
N_TOP_RESULTS = 10


def load_cardio_dataset() -> tuple[np.ndarray, np.ndarray]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")
    data = loadmat(DATASET_PATH)
    X = np.asarray(data["X"], dtype=float)
    y = np.asarray(data["y"]).ravel().astype(int)
    return X, y


def pyod_to_sklearn(labels: np.ndarray) -> np.ndarray:
    # pyod: 0 inlier, 1 outlier -> sklearn: 1 inlier, -1 outlier
    return -2 * labels + 1


def parameter_grid(contamination: float) -> list[dict[str, list]]:
    nus = sorted({*NUS, round(contamination, 4)})
    return [
        {
            "ocsvm__kernel": ["linear"],
            "ocsvm__nu": nus,
        },
        {
            "ocsvm__kernel": ["rbf", "sigmoid", "poly"],
            "ocsvm__gamma": list(GAMMAS),
            "ocsvm__nu": nus,
        },
    ]


def main() -> None:
    X, y = load_cardio_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    contamination = float(y_train.mean())
    y_train_sklearn = pyod_to_sklearn(y_train)
    y_test_sklearn = pyod_to_sklearn(y_test)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ocsvm", OneClassSVM()),
        ]
    )
    search = GridSearchCV(
        pipeline,
        parameter_grid(contamination),
        scoring="balanced_accuracy",
        cv=N_FOLDS,
        n_jobs=-1,
    )
    search.fit(X_train, y_train_sklearn)

    test_predictions = search.best_estimator_.predict(X_test)
    test_balanced_accuracy = balanced_accuracy_score(y_test_sklearn, test_predictions)

    cv_results = search.cv_results_
    order = np.argsort(cv_results["rank_test_score"])[:N_TOP_RESULTS]
    table_data = [
        [
            str(cv_results["rank_test_score"][index]),
            cv_results["params"][index]["ocsvm__kernel"],
            str(cv_results["params"][index].get("ocsvm__gamma", "-")),
            f"{cv_results['params'][index]['ocsvm__nu']:.4f}",
            f"{cv_results['mean_test_score'][index]:.4f}",
            f"{cv_results['std_test_score'][index]:.4f}",
        ]
        for index in order
    ]

    figure, axes = plt.subplots(figsize=(10, 6))
    axes.axis("off")
    axes.set_title("OneClassSVM grid search on cardio")
    axes.text(
        0.02,
        0.97,
        (
            f"Train contamination: {contamination:.4f}\n"
            f"Best parameters: {search.best_params_}\n"
            f"Best CV balanced accuracy: {search.best_score_:.4f}\n"
            f"Test balanced accuracy: {test_balanced_accuracy:.4f}\n\n"
            f"Top {N_TOP_RESULTS} configurations ({N_FOLDS}-fold CV)"
        ),
        va="top",
        fontsize=10,
    )
    results_table = axes.table(
        cellText=table_data,
        colLabels=["Rank", "Kernel", "Gamma", "nu", "Mean BA", "Std BA"],
        cellLoc="center",
        bbox=[0.02, 0.02, 0.96, 0.7],
    )
    results_table.auto_set_font_size(False)
    results_table.set_fontsize(9)
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("ex2.png"), dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
