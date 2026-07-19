from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from utils import PIPELINE_FILE, REPORT_DIR, confidence_score, risk_level


REQUIRED_INPUTS = {
    "amt": 0.0,
    "gender": "M",
    "merchant": "unknown",
    "category": "misc_net",
    "city": "unknown",
    "state": "NA",
    "zip": 0,
    "dob": "1990-01-01",
    "trans_date_trans_time": "2026-01-01 12:00:00",
    "lat": 0.0,
    "long": 0.0,
    "merch_lat": 0.0,
    "merch_long": 0.0,
    "cc_num": "0",
    "city_pop": 0,
    "job": "unknown",
}


def load_model(model_path: str | Path = PIPELINE_FILE) -> Any:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            "No trained model found. Place fraudTrain.csv in data/ and run "
            "`python train.py --sample-rows 50000` first."
        )
    return joblib.load(path)


def normalize_input(payload: dict[str, Any]) -> pd.DataFrame:
    row = REQUIRED_INPUTS.copy()
    row.update({key: value for key, value in payload.items() if value is not None})
    return pd.DataFrame([row])


def predict_transaction(payload: dict[str, Any], model_path: str | Path = PIPELINE_FILE) -> dict[str, Any]:
    model = load_model(model_path)
    frame = normalize_input(payload)
    probability = float(model.predict_proba(frame)[0, 1])
    prediction = int(probability >= 0.5)
    return {
        "prediction": "Fraud" if prediction else "Legitimate",
        "is_fraud": prediction,
        "fraud_probability": round(probability, 5),
        "confidence_score": confidence_score(probability),
        "risk_level": risk_level(probability),
    }


def batch_predict(input_csv: str | Path, output_csv: str | Path | None = None) -> pd.DataFrame:
    model = load_model()
    data = pd.read_csv(input_csv)
    probabilities = model.predict_proba(data)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    result = data.copy()
    result["fraud_probability"] = probabilities.round(5)
    result["prediction"] = ["Fraud" if value else "Legitimate" for value in predictions]
    result["risk_level"] = [risk_level(float(probability)) for probability in probabilities]
    output_path = Path(output_csv) if output_csv else REPORT_DIR / "batch_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict credit card fraud.")
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--amount", type=float, default=99.99)
    parser.add_argument("--gender", default="M")
    parser.add_argument("--merchant", default="fraud_Rippin, Kub and Mann")
    parser.add_argument("--category", default="misc_net")
    parser.add_argument("--city", default="Moravian Falls")
    parser.add_argument("--state", default="NC")
    parser.add_argument("--zip", type=int, default=28654)
    parser.add_argument("--age", type=int, default=35)
    parser.add_argument("--datetime", default="2026-01-01 12:00:00")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.input_csv:
        print(batch_predict(args.input_csv, args.output_csv).tail())
    else:
        dob_year = 2026 - args.age
        print(
            predict_transaction(
                {
                    "amt": args.amount,
                    "gender": args.gender,
                    "merchant": args.merchant,
                    "category": args.category,
                    "city": args.city,
                    "state": args.state,
                    "zip": args.zip,
                    "dob": f"{dob_year}-01-01",
                    "trans_date_trans_time": args.datetime,
                }
            )
        )
