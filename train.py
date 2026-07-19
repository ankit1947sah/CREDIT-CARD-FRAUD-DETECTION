from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from preprocessing import (
    FraudFeatureEngineer,
    build_preprocessor,
    clean_data,
    data_quality_report,
    load_dataset,
    split_features_target,
)
from utils import METRICS_FILE, MODEL_FILE, PIPELINE_FILE, TEST_FILE, TRAIN_FILE, configure_logging, ensure_directories, save_json

warnings.filterwarnings("ignore")
LOGGER = logging.getLogger(__name__)


def optional_models(random_state: int) -> dict[str, object]:
    models: dict[str, object] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    except Exception:
        LOGGER.warning("XGBoost is unavailable; skipping it.")
    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=64,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    except Exception:
        LOGGER.warning("LightGBM is unavailable; skipping it.")
    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(
            iterations=350,
            depth=8,
            learning_rate=0.07,
            loss_function="Logloss",
            verbose=False,
            random_seed=random_state,
            auto_class_weights="Balanced",
        )
    except Exception:
        LOGGER.warning("CatBoost is unavailable; skipping it.")
    return models


def evaluate_model(name: str, pipeline: ImbPipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, object]:
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 5),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 5),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 5),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 5),
        "pr_auc": round(float(average_precision_score(y_test, probabilities)), 5),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, zero_division=0, output_dict=True),
    }


def train_all(train_path: Path, test_path: Path | None, sample_rows: int | None, tune: bool) -> dict[str, object]:
    ensure_directories()
    train_df = clean_data(load_dataset(train_path))
    if sample_rows:
        train_df = train_df.sample(min(sample_rows, len(train_df)), random_state=42)
    LOGGER.info("Data quality: %s", data_quality_report(train_df))
    X, y = split_features_target(train_df)
    stratify = y if y.nunique() == 2 else None
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=stratify,
        random_state=42,
    )
    models = optional_models(random_state=42)
    results = []
    trained_pipelines = {}
    for name, model in models.items():
        LOGGER.info("Training %s", name)
        feature_engineer = FraudFeatureEngineer()
        engineered_preview = feature_engineer.fit(X_train).transform(X_train.head(1000))
        preprocessor = build_preprocessor(engineered_preview)
        pipeline = ImbPipeline(
            steps=[
                ("features", FraudFeatureEngineer()),
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42, k_neighbors=3)),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(name, pipeline, X_valid, y_valid)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        try:
            cv_scores = cross_val_score(pipeline, X_train, y_train, scoring="f1", cv=cv, n_jobs=-1)
            metrics["cv_f1_mean"] = round(float(np.mean(cv_scores)), 5)
            metrics["cv_f1_std"] = round(float(np.std(cv_scores)), 5)
        except Exception as exc:
            metrics["cv_error"] = str(exc)
        results.append(metrics)
        trained_pipelines[name] = pipeline
    comparison = sorted(results, key=lambda item: (item["f1"], item["roc_auc"], item["recall"]), reverse=True)
    best_name = comparison[0]["model"]
    best_pipeline = trained_pipelines[best_name]
    if tune and best_name in {"Random Forest", "XGBoost", "LightGBM"}:
        LOGGER.info("Tuning %s", best_name)
        param_grid = {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [5, 8, 12, 16],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.12],
        }
        valid_grid = {key: value for key, value in param_grid.items() if key in best_pipeline.get_params()}
        search = RandomizedSearchCV(best_pipeline, valid_grid, n_iter=min(8, len(valid_grid) * 3), scoring="f1", cv=3, n_jobs=-1)
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_
        comparison.insert(0, evaluate_model(f"{best_name} Tuned", best_pipeline, X_valid, y_valid))
    joblib.dump(best_pipeline, PIPELINE_FILE)
    joblib.dump(best_pipeline, MODEL_FILE)
    payload = {
        "best_model": comparison[0]["model"],
        "selection_reason": "Best model selected by F1 score with ROC-AUC and recall as tie breakers for imbalanced fraud detection.",
        "comparison": comparison,
    }
    if test_path and test_path.exists():
        test_df = clean_data(load_dataset(test_path))
        X_test, y_test = split_features_target(test_df)
        payload["holdout_test"] = evaluate_model(payload["best_model"], best_pipeline, X_test, y_test)
    save_json(payload, METRICS_FILE)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train credit card fraud detection models.")
    parser.add_argument("--train", type=Path, default=TRAIN_FILE)
    parser.add_argument("--test", type=Path, default=TEST_FILE)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--tune", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_args()
    metrics = train_all(args.train, args.test, args.sample_rows, args.tune)
    print(pd.DataFrame(metrics["comparison"])[["model", "precision", "recall", "f1", "roc_auc", "pr_auc"]])
