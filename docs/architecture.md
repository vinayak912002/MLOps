# MLOps Platform Architecture

## Overview
This document describes the architecture of the production-grade MLOps platform for Credit Card Fraud Detection.

## Architecture Diagram
```mermaid
graph TD
    subgraph Data Ingestion
        A[Raw CSV Data] --> B[ZenML Data Loader]
        B --> C[Data Validation]
    end
    
    subgraph Feature Engineering
        C --> D[Feature Prep & Split]
    end
    
    subgraph Training
        D --> E[Model Training]
        E --> F[Model Evaluation]
        F --> G[Model Registry MLflow]
    end
    
    subgraph Control Plane
        H[ZenML Orchestrator] --> B
        H --> D
        H --> E
        H --> F
    end
    
    subgraph Artifact Storage
        E --> I[(MinIO S3)]
        G --> I
        H --> J[(PostgreSQL)]
    end
    
    subgraph Serving Layer
        G --> K[FastAPI Model Serving]
        K --> L[Prometheus Metrics]
        L --> M[Grafana Dashboards]
    end
    
    subgraph Retraining Workflow
        N[New Data Arrives] --> H
    end
```

## Components
1. **Control Plane**: ZenML handles pipeline execution and tracking metadata.
2. **Experiment Tracking & Model Registry**: MLflow records all experiments and versions models (Staging, Production).
3. **Artifact Storage**: MinIO (S3 compatible) stores model binaries, datasets, and pipeline artifacts.
4. **Metadata Store**: PostgreSQL stores ZenML and MLflow metadata.
5. **Serving Layer**: FastAPI exposes the `/predict` endpoint, loading the latest Production model from MLflow.
6. **Monitoring**: Prometheus scrapes FastAPI metrics. Grafana visualizes these metrics for drift and application health.

## Design Decisions
- **ZenML**: Chosen for framework-agnostic pipeline orchestration, allowing local execution and easy cloud transition.
- **MLflow**: Industry standard for experiment tracking and model registry.
- **MinIO**: Enables S3-compatible storage locally, making the transition to AWS seamless.
- **FastAPI**: High performance and native async support for model serving.
- **Prometheus/Grafana**: Standard observability stack for tracking operational and model metrics.
