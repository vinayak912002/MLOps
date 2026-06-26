# Credit Card Fraud Detection MLOps Platform

## Objective
Production-grade MLOps platform demonstrating a complete, reproducible machine learning lifecycle using ZenML, MLflow, Docker, FastAPI, and GitHub Actions.

## Repository Structure
- `/docs`: Architecture and Runbook documentation.
- `/src`: Reusable ZenML steps for ingestion, feature engineering, and training.
- `/pipelines`: ZenML pipelines (training, retraining).
- `/services/api`: FastAPI model serving application.
- `/infra`: Docker Compose setup for MLflow, MinIO, Postgres, Prometheus, Grafana.
- `/tests`: Unit tests.
- `/.github/workflows`: CI/CD pipelines.

## Quickstart

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Start Infrastructure:**
```bash
cd infra
docker compose up -d
```

3. **Configure ZenML (Optional local stack):**
```bash
zenml init
zenml integration install mlflow -y
zenml experiment-tracker register mlflow_tracker --flavor=mlflow --tracking_uri=http://localhost:5000
zenml stack register local_mlflow_stack -a default -o default -e mlflow_tracker --set
```

4. **Run Training Pipeline:**
```bash
python pipelines/training_pipeline.py
```

5. **Start API:**
```bash
cd services/api
uvicorn main:app --reload
```

## CI/CD
- GitHub Actions runs `lint-and-test` on every Pull Request to `main`.
- Deployment triggers on version tags to build and push Docker images.
- Human Approval Gate is implemented via GitHub Environment Protection Rules (requiring manual approval before deploying to Production environment).

## Approval Gate & Human-in-the-loop
We require a human approval gate before pushing to production. In this repository, it is configured in the `.github/workflows/cd.yaml` pipeline where the `deploy` job relies on the `production` environment in GitHub settings. This environment requires a manual review before the deployment executes.

## Starting zenml

Start the local server.  
`zenml up --blocking`