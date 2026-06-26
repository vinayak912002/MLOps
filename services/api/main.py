from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow
import os
import pandas as pd
from prometheus_client import make_asgi_app, Counter, Histogram

app = FastAPI(title="Credit Card Fraud Detection API")

# Prometheus metrics
REQUEST_COUNT = Counter('request_count', 'App Request Count', ['method', 'endpoint', 'http_status'])
REQUEST_LATENCY = Histogram('request_latency_seconds', 'Request latency', ['endpoint'])
FRAUD_PREDICTIONS = Counter('fraud_predictions_total', 'Total number of fraudulent predictions')

# Mount prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Dummy model for testing if MLflow is not reachable
class DummyModel:
    def predict(self, df):
        return [0] * len(df)

model = DummyModel()
model_version = "v0.0.0"

@app.on_event("startup")
def load_model():
    global model, model_version
    try:
        # In Docker, MLflow is accessible at the service name 'mlflow' or via localhost if host networking
        mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(mlflow_uri)
        model_name = "credit-card-fraud-model"
        
        # Load the latest version or a specific stage
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/latest")
        model_version = "latest"
        print(f"Successfully loaded model {model_name} from MLflow!")
    except Exception as e:
        print(f"Could not load model from MLflow: {e}")

class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    Amount: float
    # Assuming V3-V28 are also present but shortened for demo

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/ready")
def readiness_check():
    if model is not None:
        return {"status": "ready"}
    raise HTTPException(status_code=503, detail="Model not loaded")

@app.post("/predict")
@REQUEST_LATENCY.labels(endpoint='/predict').time()
def predict(transaction: Transaction):
    REQUEST_COUNT.labels(method='POST', endpoint='/predict', http_status=200).inc()
    
    # Convert input to DataFrame
    df = pd.DataFrame([transaction.dict()])
    
    # Predict
    prediction = model.predict(df)[0]
    
    if prediction == 1:
        FRAUD_PREDICTIONS.inc()
        
    return {
        "prediction": int(prediction),
        "model_version": model_version,
        "request_identifier": "req-" + str(pd.Timestamp.now().timestamp())
    }
