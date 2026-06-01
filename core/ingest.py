import os
import pandas as pd
import requests


def download_data_requests(
    url="https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    output_path="data/raw/heart.csv",
):
    """Downloads the Cleveland heart disease dataset using the requests library."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"Downloading dataset from {url}...")
    response = requests.get(url)
    response.raise_for_status()

    with open(output_path, "wb") as f:
        f.write(response.content)
    print(f"Data saved to {output_path}")


def prepare_and_clean_data(
    input_path="data/raw/heart.csv", output_path="data/processed/model_ready.csv"
):
    """Loads raw data, assigns headers, cleans missing values, and saves."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    headers = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "target_raw",
    ]

    df = pd.read_csv(input_path, names=headers, na_values="?")

    # Drop rows with NaN (which were '?' in the raw data)
    df.dropna(inplace=True)

    # Binarize the target: 0 means no disease, 1-4 mean disease presence. Convert all >0 to 1.
    df["disease_present"] = df["target_raw"].apply(lambda x: 1 if x > 0 else 0)
    df.drop("target_raw", axis=1, inplace=True)

    df.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to {output_path} with {len(df)} records.")
    return df


if __name__ == "__main__":
    download_data_requests()
    prepare_and_clean_data()
