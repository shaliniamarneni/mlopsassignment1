from flask import Flask, request, jsonify, Response, g
import joblib
import pandas as pd
import os
import time
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import logging

app = Flask(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("shalu_mlops_api")

# Prometheus setup
REQUEST_COUNT = Counter(
    "shalu_api_requests", "Request count", ["endpoint", "method", "status"]
)
REQUEST_LATENCY = Histogram("shalu_api_latency", "Request latency", ["endpoint"])
PREDICTIONS = Counter("shalu_predictions", "Total predictions", ["prediction_class"])

# Load model
model_path = os.getenv("MODEL_PATH", "core/models/final_classifier.pkl")
try:
    classifier = joblib.load(model_path)
    logger.info(f"Loaded classifier from {model_path}")
except Exception as e:
    logger.error(f"Could not load classifier: {e}")
    classifier = None


@app.before_request
def start_timer():
    g.start_time = time.time()


@app.after_request
def record_metrics(response):
    if hasattr(g, "start_time"):
        latency = time.time() - g.start_time
        endpoint = request.path
        if endpoint in ["/v1/predict_disease", "/healthz"]:
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)
            REQUEST_COUNT.labels(
                endpoint=endpoint, method=request.method, status=response.status_code
            ).inc()
    return response


@app.route("/healthz", methods=["GET"])
def healthz():
    if classifier:
        return jsonify({"status": "ok", "message": "Model is loaded and ready"}), 200
    return jsonify({"status": "error", "message": "Model not loaded"}), 503


@app.route("/metrics", methods=["GET"])
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/v1/predict_disease", methods=["POST"])
def predict():
    if not classifier:
        return jsonify({"error": "Service unavailable"}), 503

    try:
        data = request.get_json()

        # Basic validation
        required_fields = [
            "age",
            "sex",
            "cp",
            "trestbps",
            "chol",
            "fbs",
            "restecg",
            "thalach",
            "exang",
            "oldpeak",
            "slope",
            "ca",
            "thal",
        ]
        if not all(field in data for field in required_fields):
            return (
                jsonify({"error": f"Missing required fields: {required_fields}"}),
                400,
            )

        # To match EXACTLY the columns from training, we pull them dynamically
        # or use df exactly
        df = pd.DataFrame([data])
        df = df[list(classifier.feature_names_in_)].copy()

        pred = int(classifier.predict(df)[0])
        prob = float(classifier.predict_proba(df)[0].max())

        PREDICTIONS.labels(prediction_class=str(pred)).inc()
        logger.info(f"Predicted class {pred} with {prob:.2f} probability")

        return jsonify({"disease_prediction": pred, "probability": prob}), 200

    except Exception as e:
        import traceback

        logger.error(f"Error during prediction: {e}")
        logger.error(traceback.format_exc())
        return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
