import os

# Set local AWS/MinIO credentials automatically if not present in the environment
os.environ.setdefault("AWS_ACCESS_KEY_ID", "minio_admin")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "minio_password")
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")

from zenml import pipeline
from src.data_ingestion import load_data, validate_data
from src.feature_engineering import prepare_features
from src.training import train_model
from src.evaluation import evaluate_model
from src.model_registry import register_model

@pipeline(enable_cache=False)
def training_pipeline():
    """Defines the training pipeline."""
    raw_data = load_data()
    validated_data = validate_data(raw_data)
    X_train, X_test, y_train, y_test = prepare_features(validated_data)
    model = train_model(X_train, y_train)
    f1 = evaluate_model(model, X_test, y_test)
    register_model(model, f1)

if __name__ == "__main__":
    training_pipeline()
