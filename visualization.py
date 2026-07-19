from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


COLOR_MAP = {"Legitimate": "#10b981", "Fraud": "#ef4444"}


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "is_fraud" in data.columns:
        data["fraud_label"] = data["is_fraud"].map({0: "Legitimate", 1: "Fraud"})
    return data


def fraud_distribution(df: pd.DataFrame) -> go.Figure:
    data = add_label(df)
    counts = data["fraud_label"].value_counts().reset_index()
    counts.columns = ["status", "transactions"]
    return px.pie(counts, names="status", values="transactions", hole=0.55, color="status", color_discrete_map=COLOR_MAP, title="Fraud vs Legitimate Transactions")


def amount_distribution(df: pd.DataFrame) -> go.Figure:
    data = add_label(df)
    return px.histogram(data, x="amt", color="fraud_label", nbins=70, marginal="box", color_discrete_map=COLOR_MAP, title="Transaction Amount Distribution")


def category_fraud(df: pd.DataFrame) -> go.Figure:
    data = df.groupby("category", as_index=False)["is_fraud"].agg(["mean", "count"]).reset_index()
    data["fraud_rate"] = data["mean"] * 100
    return px.bar(data.sort_values("fraud_rate", ascending=False).head(15), x="category", y="fraud_rate", color="count", title="Top Fraud Categories", labels={"fraud_rate": "Fraud Rate (%)", "count": "Transactions"})


def state_fraud(df: pd.DataFrame) -> go.Figure:
    data = df.groupby("state", as_index=False)["is_fraud"].mean()
    data["fraud_rate"] = data["is_fraud"] * 100
    return px.choropleth(data, locations="state", locationmode="USA-states", color="fraud_rate", scope="usa", color_continuous_scale="Reds", title="Fraud Rate by State")


def monthly_trend(df: pd.DataFrame) -> go.Figure:
    data = df.copy()
    data["trans_date_trans_time"] = pd.to_datetime(data["trans_date_trans_time"], errors="coerce")
    data["month"] = data["trans_date_trans_time"].dt.to_period("M").astype(str)
    trend = data.groupby("month", as_index=False)["is_fraud"].mean()
    trend["fraud_rate"] = trend["is_fraud"] * 100
    return px.line(trend, x="month", y="fraud_rate", markers=True, title="Monthly Fraud Trend")


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr(numeric_only=True)
    return px.imshow(corr, aspect="auto", color_continuous_scale="RdBu_r", title="Correlation Matrix")


def gender_distribution(df: pd.DataFrame) -> go.Figure:
    data = add_label(df)
    return px.histogram(data, x="gender", color="fraud_label", barmode="group", color_discrete_map=COLOR_MAP, title="Fraud Distribution by Gender")


def merchant_analysis(df: pd.DataFrame) -> go.Figure:
    data = df.groupby("merchant", as_index=False)["is_fraud"].agg(["mean", "count"]).reset_index()
    data["fraud_rate"] = data["mean"] * 100
    return px.scatter(data.sort_values("count", ascending=False).head(100), x="count", y="fraud_rate", hover_name="merchant", size="count", title="Merchant Risk Analysis")
