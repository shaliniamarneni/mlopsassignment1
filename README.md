# Shalu's Heart Disease Prediction Pipeline

This repository contains my implementation of an end-to-end MLOps pipeline for predicting heart disease using the Cleveland dataset.

## Key Architecture Differences
Unlike standard implementations, this pipeline utilizes:
1. **Data Ingestion:** Custom Python `requests` script to pull data natively from UCI.
2. **Modeling:** XGBoost and Support Vector Machines (SVM) scaled via `MinMaxScaler`. 
3. **Serving:** A Flask-based REST API served via Waitress for robust WSGI deployment on Windows/Linux.
4. **CI/CD:** Integrated Trivy security scanning alongside standard linting and testing steps.

## Quick Start
```bash
# Clone the repository
git clone <your_github_repo_url>
cd heart-disease-mlops-shalu

# Environment Setup
python -m venv venv
source venv/Scripts/activate 
pip install -r requirements.txt

# Execute Pipeline
python core/ingest.py
python notebooks/visualize.py
python core/train_models.py

# Test & Serve
pytest tests/
python app/server.py
```

## Docker deployment
```bash
docker build -t shalu-ml-app:latest .
docker run -p 8000:8000 shalu-ml-app:latest
```
