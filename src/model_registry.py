import mlflow
from sklearn.base import ClassifierMixin
from zenml import step
from zenml.client import Client

experiment_tracker = Client().active_stack.experiment_tracker

@step(experiment_tracker=experiment_tracker.name if experiment_tracker else None)
def register_model(model: ClassifierMixin, f1_score: float) -> str:
    """Registers the model in MLflow Model Registry if performance is good."""
    if f1_score < 0.5:
        print(f"Model f1_score {f1_score} is too low. Not registering.")
        return "Model not registered."
    
    print("Logging and registering model in MLflow...")
    # This automatically logs the artifact and registers it in the MLflow Model Registry
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        registered_model_name="credit-card-fraud-model"
    )
    return "Model registered successfully."
