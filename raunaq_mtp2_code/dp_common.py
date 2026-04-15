"""
Shared configuration, data loading, preprocessing, and model helpers
for differential-privacy logistic regression experiments.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from diffprivlib.models import LogisticRegression as DPLogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class Config:
    dataset_name: str = "breast_cancer"
    test_size: float = 0.2
    base_seed: int = 42
    epsilons: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
    exp1_repeats: int = 3
    exp2_repeats: int = 5
    output_root: str = "outputs"


SUPPORTED_DATASETS = (
    "breast_cancer",
    "pima",
    "adult",
    "heart",
    "credit_g",
)

OPENML_DATA_HOME = Path(__file__).resolve().parent / ".sklearn_data"

EXPERIMENT_OUTPUT_NAMES = {
    "exp1": "experiment_1_privacy_utility",
    "exp2": "experiment_2_stability_variance",
    "exp3": "experiment_3_baseline_vs_dp",
    "exp4": "experiment_4_focused_comparison",
}


def load_dataset(dataset_name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load dataset by name and return features + binary target."""
    dataset_name = dataset_name.lower()

    if dataset_name == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
        X = data.data.copy()
        y = pd.Series(data.target, name="target")
        return X, y

    if dataset_name == "pima":
        data = fetch_openml(
            name="diabetes",
            version=1,
            as_frame=True,
            data_home=str(OPENML_DATA_HOME),
        )
        X = data.data.copy()
        y = (data.target.astype(str).str.lower() == "tested_positive").astype(int)
        return X, y

    if dataset_name == "adult":
        data = fetch_openml(
            name="adult",
            version=2,
            as_frame=True,
            data_home=str(OPENML_DATA_HOME),
        )
        X = data.data.copy()
        y = (data.target.astype(str).str.contains(">50K")).astype(int)
        return X, y

    if dataset_name == "heart":
        data = fetch_openml(
            name="heart-statlog",
            version=1,
            as_frame=True,
            data_home=str(OPENML_DATA_HOME),
        )
        X = data.data.copy()
        y = data.target.astype(int) - data.target.astype(int).min()
        return X, y

    if dataset_name == "credit_g":
        data = fetch_openml(
            name="credit-g",
            version=1,
            as_frame=True,
            data_home=str(OPENML_DATA_HOME),
        )
        X = data.data.copy()
        y = (data.target.astype(str) == "good").astype(int)
        return X, y

    raise ValueError(
        "Unsupported dataset. Use one of: "
        + ", ".join(SUPPORTED_DATASETS)
    )


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build adaptive preprocessing for mixed feature types."""
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def split_preprocess(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data and fit transform preprocessing on train only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocessor = build_preprocessor(X)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    if hasattr(X_train_proc, "toarray"):
        X_train_proc = X_train_proc.toarray()
    if hasattr(X_test_proc, "toarray"):
        X_test_proc = X_test_proc.toarray()

    return X_train_proc, X_test_proc, y_train.to_numpy(), y_test.to_numpy()


def fit_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int,
) -> dict[str, float]:
    model = LogisticRegression(max_iter=2000, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def fit_dp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epsilon: float,
    random_state: int,
) -> dict[str, float]:
    data_norm = float(np.max(np.linalg.norm(X_train, axis=1)))
    if data_norm <= 0:
        data_norm = 1.0

    model = DPLogisticRegression(
        epsilon=epsilon,
        data_norm=data_norm,
        max_iter=2000,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def save_csvs(output_dir: Path, named_frames: Iterable[tuple[str, pd.DataFrame]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in named_frames:
        frame.to_csv(output_dir / f"{name}.csv", index=False)


def exp_dir(cfg: Config, name: str) -> Path:
    """Per-experiment output folder under output_root and dataset name."""
    labeled_name = EXPERIMENT_OUTPUT_NAMES.get(name, name)
    return Path(cfg.output_root) / cfg.dataset_name / labeled_name


def build_config(dataset_name: str | None = None) -> Config:
    """Create config with optional dataset override."""
    cfg = Config()
    if dataset_name is None:
        return cfg
    return Config(
        dataset_name=dataset_name,
        test_size=cfg.test_size,
        base_seed=cfg.base_seed,
        epsilons=cfg.epsilons,
        exp1_repeats=cfg.exp1_repeats,
        exp2_repeats=cfg.exp2_repeats,
        output_root=cfg.output_root,
    )


def parse_dataset_arg() -> str | None:
    """Parse optional dataset override from CLI."""
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default=None,
        help="Dataset to run. Defaults to breast_cancer.",
    )
    args = parser.parse_args()
    return args.dataset
