from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import time

app = FastAPI(title="Self-Regulating ML Service")

model = joblib.load("model.joblib")

CONFIDENCE_THRESHOLD = 0.65

metrics = {
    "total_requests": 0,
    "positive_count": 0,
    "negative_count": 0,
    "low_confidence_count": 0,
    "total_latency_seconds": 0.0,
}

class PredictRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"status": "alive"}

@app.post("/predict")
def predict(request: PredictRequest):
    start = time.time()
    probabilities = model.predict_proba([request.text])[0]
    confidence = max(probabilities)              
    prediction = model.predict([request.text])[0]
    sentiment = "positive" if prediction == 1 else "negative"

    latency = time.time() - start

    if confidence < CONFIDENCE_THRESHOLD:
        metrics["low_confidence_count"] += 1
        result = {
            "text": request.text,
            "sentiment": "uncertain",            
            "confidence": round(float(confidence), 3),
            "note": "Below confidence threshold - flagged for review",
        }
    else:
        result = {
            "text": request.text,
            "sentiment": sentiment,
            "confidence": round(float(confidence), 3),
        }

    metrics["total_requests"] += 1
    metrics["total_latency_seconds"] += latency
    if prediction == 1:
        metrics["positive_count"] += 1
    else:
        metrics["negative_count"] += 1

    return result

@app.get("/metrics")
def get_metrics():
    total = metrics["total_requests"]
    avg_latency = metrics["total_latency_seconds"] / total if total > 0 else 0
    uncertainty_rate = metrics["low_confidence_count"] / total if total > 0 else 0
    return {
        "total_requests": total,
        "positive_count": metrics["positive_count"],
        "negative_count": metrics["negative_count"],
        "low_confidence_count": metrics["low_confidence_count"],
        "uncertainty_rate": round(uncertainty_rate, 3),
        "average_latency_ms": round(avg_latency * 1000, 2),
    }

@app.get("/health")
def health():
    total = metrics["total_requests"]
    uncertainty_rate = metrics["low_confidence_count"] / total if total > 0 else 0
    if uncertainty_rate > 0.5 and total >= 5:
        status = "degraded"                     
        message = "High uncertainty rate - model may need retraining"
    else:
        status = "healthy"
        message = "Operating within normal parameters"
    return {"status": status, "uncertainty_rate": round(uncertainty_rate, 3), "message": message}