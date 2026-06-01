import os
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import joblib


def load_and_split(data_path="data/processed/model_ready.csv"):
    df = pd.read_csv(data_path)
    X = df.drop("disease_present", axis=1)
    y = df["disease_present"]
    # Use different split ratio and random state for variation
    return train_test_split(X, y, test_size=0.25, random_state=77)


def get_metrics(y_true, y_pred, y_prob=None):
    metrics = {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred),
        "rec": recall_score(y_true, y_pred),
    }
    if y_prob is not None:
        metrics["auc"] = roc_auc_score(y_true, y_prob)
    return metrics


def run_experiment():
    X_train, X_test, y_train, y_test = load_and_split()

    # Opt-out of mlflow local file storage exception locally
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Shalu_Heart_Disease_Project")

    # Model A: Support Vector Machine (SVC)
    with mlflow.start_run(run_name="SVM_Classifier"):
        svm_pipe = Pipeline(
            [
                ("minmax", MinMaxScaler()),
                ("svm", SVC(probability=True, random_state=77, kernel="rbf")),
            ]
        )

        svm_pipe.fit(X_train, y_train)
        preds = svm_pipe.predict(X_test)
        probs = svm_pipe.predict_proba(X_test)[:, 1]

        metrics = get_metrics(y_test, preds, probs)

        mlflow.log_params(
            {"algorithm": "SVM", "scaler": "MinMaxScaler", "kernel": "rbf"}
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(svm_pipe, "model")
        print(f"SVM Metrics: {metrics}")

    # Model B: XGBoost
    with mlflow.start_run(run_name="XGBoost_Classifier"):
        xgb_pipe = Pipeline(
            [
                ("minmax", MinMaxScaler()),
                (
                    "xgb",
                    XGBClassifier(
                        n_estimators=50,
                        learning_rate=0.1,
                        random_state=77,
                        use_label_encoder=False,
                        eval_metric="logloss",
                    ),
                ),
            ]
        )

        xgb_pipe.fit(X_train, y_train)
        preds = xgb_pipe.predict(X_test)
        probs = xgb_pipe.predict_proba(X_test)[:, 1]

        metrics = get_metrics(y_test, preds, probs)

        mlflow.log_params(
            {"algorithm": "XGBoost", "n_estimators": 50, "learning_rate": 0.1}
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(xgb_pipe, "model")
        print(f"XGBoost Metrics: {metrics}")

        # Save XGBoost as the final artifact
        os.makedirs("core/models", exist_ok=True)
        joblib.dump(xgb_pipe, "core/models/final_classifier.pkl")
        print("XGBoost pipeline saved to core/models/final_classifier.pkl")


if __name__ == "__main__":
    run_experiment()
