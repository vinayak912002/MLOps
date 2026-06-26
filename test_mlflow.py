import os
import mlflow

# Tell local Python how to talk to the Docker Infrastructure
os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
os.environ["AWS_ACCESS_KEY_ID"] = "minio_admin"
os.environ["AWS_SECRET_ACCESS_KEY"] = "minio_password"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Network_Test")

with mlflow.start_run():
    mlflow.log_metric("test_metric", 0.99)
    print("Success! Metric logged to Docker MLflow.")