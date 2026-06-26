# MLOps Runbook

## Local Deployment
To run the platform locally:

1. Start infrastructure services:
```bash
cd infra
docker compose up -d
```
This starts Postgres, MinIO, MLflow, Prometheus, and Grafana.

2. Access the UIs:
- MLflow: http://localhost:5000
- MinIO: http://localhost:9001 (minio_admin / minio_password)
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin / admin)

3. Start FastAPI Service:
```bash
cd services/api
docker build -t fraud-api .
docker run -p 8000:8000 --network="host" fraud-api
```

## Retraining Workflow
To trigger retraining on new data:
```bash
python pipelines/retraining_pipeline.py --data-path data/new_creditcard.csv
```

## Monitoring
Check Grafana dashboard for:
- Request Count
- Latency
- Fraud Prediction Count (useful to monitor prediction drift)

## Rollback Procedure
If the Production model degrades:
1. Go to MLflow UI (http://localhost:5000).
2. Navigate to "Models" -> "credit-card-fraud-model".
3. Select the current "Production" version and transition it to "Archived".
4. Select the previous stable version and transition it to "Production".
5. Restart the FastAPI service to load the new Production model:
```bash
docker restart <api_container_id>
```
