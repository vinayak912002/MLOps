import click
from zenml import pipeline
from src.data_ingestion import load_data, validate_data
from src.feature_engineering import prepare_features
from src.training import train_model
from src.evaluation import evaluate_model
from src.model_registry import register_model

@pipeline
def retraining_pipeline(data_path: str):
    """Defines the retraining pipeline. Triggered on new data."""
    raw_data = load_data(data_path=data_path)
    validated_data = validate_data(raw_data)
    X_train, X_test, y_train, y_test = prepare_features(validated_data)
    model = train_model(X_train, y_train)
    f1 = evaluate_model(model, X_test, y_test)
    register_model(model, f1)

@click.command()
@click.option('--data-path', default='data/creditcard_new.csv', help='Path to new training data')
def main(data_path: str):
    """Entry point for retraining workflow."""
    print(f"Starting retraining pipeline with data from {data_path}")
    retraining_pipeline(data_path=data_path)

if __name__ == "__main__":
    main()
