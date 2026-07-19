from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "is_fraud"
DROP_COLUMNS = {"Unnamed: 0", "trans_num", "cc_num", "first", "last", "street", "unix_time"}


@dataclass(frozen=True)
class DataQualityReport:
    rows: int
    columns: int
    duplicate_rows: int
    missing_values: dict[str, int]
    dtypes: dict[str, str]
    target_distribution: dict[str, int]


def load_dataset(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"{file_path} was not found. Download fraudTrain.csv and fraudTest.csv "
            "from https://www.kaggle.com/datasets/kartik2112/fraud-detection "
            "and place them in the data folder."
        )
    return pd.read_csv(file_path)


def data_quality_report(df: pd.DataFrame) -> DataQualityReport:
    target_counts = {}
    if TARGET_COLUMN in df.columns:
        target_counts = df[TARGET_COLUMN].value_counts(dropna=False).astype(int).to_dict()
        target_counts = {str(key): value for key, value in target_counts.items()}
    return DataQualityReport(
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        duplicate_rows=int(df.duplicated().sum()),
        missing_values=df.isna().sum().astype(int).to_dict(),
        dtypes={column: str(dtype) for column, dtype in df.dtypes.items()},
        target_distribution=target_counts,
    )


def haversine_distance(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    radius_km = 6371.0
    lat1_rad = np.radians(lat1.astype(float))
    lon1_rad = np.radians(lon1.astype(float))
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    area = np.sin(delta_lat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
    return 2 * radius_km * np.arcsin(np.sqrt(area))


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self) -> None:
        self.merchant_frequency_: dict[str, float] = {}
        self.customer_frequency_: dict[str, float] = {}
        self.customer_avg_amount_: dict[str, float] = {}
        self.global_avg_amount_: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FraudFeatureEngineer":
        data = X.copy()
        self.global_avg_amount_ = float(data.get("amt", pd.Series([0])).mean())
        if "merchant" in data.columns:
            self.merchant_frequency_ = data["merchant"].astype(str).value_counts(normalize=True).to_dict()
        if "cc_num" in data.columns:
            customers = data["cc_num"].astype(str)
            self.customer_frequency_ = customers.value_counts(normalize=True).to_dict()
            if "amt" in data.columns:
                self.customer_avg_amount_ = data.assign(_customer=customers).groupby("_customer")["amt"].mean().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()
        if "trans_date_trans_time" in data.columns:
            dt = pd.to_datetime(data["trans_date_trans_time"], errors="coerce")
            data["transaction_hour"] = dt.dt.hour.fillna(0).astype(int)
            data["transaction_day"] = dt.dt.day.fillna(1).astype(int)
            data["transaction_month"] = dt.dt.month.fillna(1).astype(int)
            data["transaction_weekday"] = dt.dt.dayofweek.fillna(0).astype(int)
            data["is_weekend"] = data["transaction_weekday"].isin([5, 6]).astype(int)
        if {"dob"}.issubset(data.columns):
            dob = pd.to_datetime(data["dob"], errors="coerce")
            reference = pd.Timestamp("2026-01-01")
            if "trans_date_trans_time" in data.columns:
                reference_series = pd.to_datetime(data["trans_date_trans_time"], errors="coerce").fillna(reference)
                data["age"] = ((reference_series - dob).dt.days / 365.25).fillna(0).clip(lower=0)
            else:
                data["age"] = ((reference - dob).dt.days / 365.25).fillna(0).clip(lower=0)
        if "amt" in data.columns:
            data["amount_log"] = np.log1p(data["amt"].clip(lower=0))
            data["amount_bucket"] = pd.cut(
                data["amt"],
                bins=[-math.inf, 10, 50, 100, 500, math.inf],
                labels=["micro", "small", "medium", "large", "extreme"],
            ).astype(str)
        if "age" in data.columns:
            data["age_group"] = pd.cut(
                data["age"],
                bins=[-1, 24, 34, 44, 54, 64, math.inf],
                labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            ).astype(str)
        if {"lat", "long", "merch_lat", "merch_long"}.issubset(data.columns):
            data["distance_km"] = haversine_distance(data["lat"], data["long"], data["merch_lat"], data["merch_long"])
        if "merchant" in data.columns:
            data["merchant_frequency"] = data["merchant"].astype(str).map(self.merchant_frequency_).fillna(0.0)
        if "cc_num" in data.columns:
            customer = data["cc_num"].astype(str)
            data["customer_frequency"] = customer.map(self.customer_frequency_).fillna(0.0)
            data["customer_avg_amount"] = customer.map(self.customer_avg_amount_).fillna(self.global_avg_amount_)
            data["amount_vs_customer_avg"] = data.get("amt", 0) / (data["customer_avg_amount"] + 1)
        return data.drop(columns=[column for column in DROP_COLUMNS if column in data.columns], errors="ignore")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy().drop_duplicates()
    if TARGET_COLUMN in data.columns:
        data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    return data


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in training data.")
    return df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN].astype(int)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
