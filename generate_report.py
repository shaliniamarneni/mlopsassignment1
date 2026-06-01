import markdown
import os

markdown_text = """
# MLOps Experimental Learning Assignment: Heart Disease Prediction

## 1. Setup and Install Instructions
To set up the environment and run this project, follow these steps:
```bash
# Clone the repository
git clone <repository_url>
cd heart-disease-mlops-shalu

# Create and activate virtual environment
python -m venv venv
source venv/Scripts/activate  # On Windows

# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python core/ingest.py
python notebooks/visualize.py
python core/train_models.py

# Run tests
pytest tests/

# Run the API server locally
python app/server.py
```

## 2. EDA and Modelling Choices
**Exploratory Data Analysis (EDA):**
- Data was acquired natively using `requests` from the UCI ML Repository URL.
- EDA involved checking class balance, plotting histograms of numerical features to understand distributions, and generating a correlation heatmap.
- Visualizations were customized using `ggplot` styles and the `viridis`/`Spectral` colormaps to ensure clarity and originality. 

### Class Balance
<img src="screenshots/target_distribution.png" width="400">

### Histograms
<img src="screenshots/feature_histograms.png" width="600">

### Correlation Heatmap
<img src="screenshots/pearson_correlation.png" width="600">

**Modeling Choices:**
- **Data Preprocessing:** Min-Max scaling was applied using `sklearn.preprocessing.MinMaxScaler` to normalize numerical features.
- **Models:** Two distinct models were evaluated:
  1. **Support Vector Machine (SVC):** With an RBF kernel.
  2. **XGBoost Classifier:** A powerful gradient boosting tree model.
- **Selection:** XGBoost demonstrated robust performance across metrics like precision, recall, and ROC-AUC, hence it was selected as the final model to serve.

## 3. Experiment Tracking Summary
- **MLflow** was utilized to track experiments.
- A local file-based tracking URI `file:./mlruns` was configured.
- For each model, we logged Parameters (Model algorithm, scaling method, hyperparameters), Metrics (Accuracy, Precision, Recall, and AUC), and Artifacts.

## 4. Architecture Diagram
```text
[UCI Cleveland Data] --> [core/ingest.py] --> [Processed Data]
                                                      |
                                                      v
                                              [core/train_models.py] <---> [MLflow]
                                                      |
                                                      v
                                        [core/models/final_classifier.pkl]
                                                      |
                                                      v
                                                [Flask API]
                                                      |
                                                      v
[GitHub Actions (CI/CD)] ---> Security Scan ---> Build Docker 
                                                      |
                                                      v
                                           [Kubernetes Deployment]
                                            /                  \\
                                   [Prometheus]             [Load Balancer]
```

## 5. CI/CD and Deployment Workflow Screenshots
A GitHub actions pipeline is defined in `.github/workflows/production_pipeline.yml`. It performs:
- Code Linting with `black`
- Data Processing
- Model Training
- Pytest execution
- Docker image building
- **Trivy Vulnerability Scanning**

Deployment manifests are present in `k8s/` containing Deployment, Prometheus, and LoadBalancer Service definitions.

## 6. Link to Code Repository
The complete code structure is available locally in the `heart-disease-mlops-shalu` directory and follows standard GitHub repository structures.
"""

html_content = markdown.markdown(markdown_text, extensions=["fenced_code"])

full_html = f"""
<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; max-width: 800px; margin: 0 auto; padding: 20px; color: #2c3e50; }}
        h1, h2, h3 {{ color: #2980b9; }}
        pre {{ background-color: #ecf0f1; padding: 10px; border-radius: 5px; overflow-x: auto; border-left: 4px solid #3498db; }}
        img {{ max-width: 100%; height: auto; border: 1px solid #bdc3c7; margin: 10px 0; border-radius: 4px; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); }}
    </style>
</head>
<body>
    {html_content}
</body>
</html>
"""

with open("Shalu_Final_Report.html", "w", encoding="utf-8") as f:
    f.write(full_html)

print("Generated Shalu_Final_Report.html successfully!")
