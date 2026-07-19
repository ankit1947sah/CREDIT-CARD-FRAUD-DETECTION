from __future__ import annotations

from flask import Flask, jsonify, request

from predict import predict_transaction


app = Flask(__name__)


@app.get("/health")
def health() -> tuple[dict[str, str], int]:
    return {"status": "ok"}, 200


@app.post("/predict")
def predict() -> tuple[dict, int]:
    try:
        payload = request.get_json(force=True)
        return jsonify(predict_transaction(payload)), 200
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
