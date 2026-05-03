"""
ML layer — regression and classification on the gold feature table.

Regression    : HistGradientBoostingRegressor  vs  RandomForestRegressor  (RMSE, MAE, R2)
Classification: HistGradientBoostingClassifier vs  RandomForestClassifier (accuracy, F1, AUC)

Each run logs parameters, metrics, fitted model, and gold table version to MLflow.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import polars as pl
from deltalake import DeltaTable
from loguru import logger
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

import config


def _load_features(gold_feat_path: str) -> tuple[pl.DataFrame, int]:
    """Return (feature DataFrame, Delta version) from the gold feature table."""
    delta_version = DeltaTable(gold_feat_path).version()
    logger.info(f"ML | loading gold features | Delta version={delta_version}")

    df = (
        pl.scan_delta(gold_feat_path)
        .select(config.FEATURE_COLS + [config.TARGET_REG, config.TARGET_CLF])
        .drop_nulls()
        .collect()
    )
    logger.info(f"ML | feature rows: {len(df):,}")
    return df, delta_version


_CAT_COLS = ["IATA_Code_Operating_Airline", "Origin", "Dest", "route"]
_NUM_COLS = [c for c in config.FEATURE_COLS if c not in _CAT_COLS]


def _encode(df: pl.DataFrame) -> tuple[np.ndarray, OrdinalEncoder]:
    """Ordinal-encode categoricals; stack with numeric columns into a float32 matrix."""
    cat_data = df.select(_CAT_COLS).to_pandas()
    num_data = df.select(_NUM_COLS).to_numpy()

    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    ).fit(cat_data)

    cat_encoded = enc.transform(cat_data)
    X = np.hstack([num_data, cat_encoded]).astype(np.float32)
    return X, enc


def _log_feature_importance(model, feature_names: list[str]) -> None:
    """Save feature importances as CSV artifact in the active MLflow run."""
    if not hasattr(model, "feature_importances_"):
        return

    importance = sorted(
        zip(feature_names, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    lines = ["feature,importance"] + [f"{f},{i:.6f}" for f, i in importance]

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False
    ) as tmp:
        tmp.write("\n".join(lines))
        tmp_path = tmp.name

    mlflow.log_artifact(tmp_path, artifact_path="feature_importance")
    Path(tmp_path).unlink(missing_ok=True)


def train_regression(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    gold_version: int,
) -> None:
    models = {
        "HistGradientBoosting_reg": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=config.RANDOM_SEED,
        ),
        "RandomForest_reg": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            n_jobs=-1,
            random_state=config.RANDOM_SEED,
        ),
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            logger.info(f"ML | regression | training {name}...")
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            rmse = np.sqrt(mean_squared_error(y_test, preds))
            mae  = mean_absolute_error(y_test, preds)
            r2   = r2_score(y_test, preds)

            mlflow.log_params({
                "model_class":    type(model).__name__,
                "gold_version":   gold_version,
                "test_size":      config.TEST_SIZE,
                "random_seed":    config.RANDOM_SEED,
                "delay_threshold": config.DELAY_THRESHOLD_MIN,
                **{k: v for k, v in model.get_params().items()
                   if k in ("max_iter", "n_estimators", "learning_rate",
                            "max_depth", "n_jobs")},
            })
            mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
            mlflow.sklearn.log_model(model, artifact_path="model")
            _log_feature_importance(model, feature_names)

            logger.info(f"ML | {name} | RMSE={rmse:.2f} MAE={mae:.2f} R²={r2:.3f}")


def train_classification(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    gold_version: int,
) -> None:
    models = {
        "HistGradientBoosting_clf": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
        ),
        "RandomForest_clf": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            n_jobs=-1,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
        ),
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            logger.info(f"ML | classification | training {name}...")
            model.fit(X_train, y_train)
            preds      = model.predict(X_test)
            preds_prob = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba")
                else preds.astype(float)
            )

            acc = accuracy_score(y_test, preds)
            f1  = f1_score(y_test, preds, average="binary")
            auc = roc_auc_score(y_test, preds_prob)

            mlflow.log_params({
                "model_class":     type(model).__name__,
                "gold_version":    gold_version,
                "test_size":       config.TEST_SIZE,
                "random_seed":     config.RANDOM_SEED,
                "delay_threshold": config.DELAY_THRESHOLD_MIN,
                **{k: v for k, v in model.get_params().items()
                   if k in ("max_iter", "n_estimators", "learning_rate",
                            "max_depth", "class_weight")},
            })
            mlflow.log_metrics({"accuracy": acc, "f1": f1, "roc_auc": auc})
            mlflow.sklearn.log_model(model, artifact_path="model")
            _log_feature_importance(model, feature_names)

            logger.info(f"ML | {name} | acc={acc:.3f} f1={f1:.3f} AUC={auc:.3f}")


def run_ml(gold_feat_path: str) -> None:
    mlflow.set_tracking_uri(config.MLFLOW_URI)

    client = mlflow.MlflowClient()
    if client.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        client.create_experiment(
            config.MLFLOW_EXPERIMENT,
            artifact_location=config.MLFLOW_ARTIFACT_ROOT,
        )
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    df, gold_version = _load_features(gold_feat_path)

    X, encoder = _encode(df)
    y_reg = df[config.TARGET_REG].to_numpy()
    y_clf = df[config.TARGET_CLF].to_numpy()

    feature_names = _NUM_COLS + _CAT_COLS

    X_tr, X_te, yr_tr, yr_te = train_test_split(
        X, y_reg, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
    )
    _, _, yc_tr, yc_te = train_test_split(
        X, y_clf, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
    )

    train_regression(X_tr, X_te, yr_tr, yr_te, feature_names, gold_version)
    train_classification(X_tr, X_te, yc_tr, yc_te, feature_names, gold_version)

    logger.info(f"ML | all runs logged to MLflow at {config.MLFLOW_URI}")
    logger.info(f"ML | gold table version used: {gold_version}")