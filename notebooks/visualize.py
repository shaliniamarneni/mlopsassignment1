import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


def generate_visualizations(
    data_path="data/processed/model_ready.csv", output_dir="screenshots"
):
    """Generates and saves EDA visualizations with a unique style."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)

    # Use a different style and palette
    plt.style.use("ggplot")
    custom_palette = "viridis"

    # 1. Class Balance (Bar Chart)
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x="disease_present", data=df, palette=custom_palette)
    plt.title("Target Variable Distribution (0: Healthy, 1: Sick)", fontsize=14, pad=15)
    plt.xlabel("Heart Disease Status")
    plt.ylabel("Patient Count")

    # Add values on bars for uniqueness
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height()}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="baseline",
            fontsize=12,
            color="black",
            xytext=(0, 5),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/target_distribution.png", dpi=300)
    plt.close()

    # 2. Histograms (Different subset and layout)
    features_to_plot = ["age", "trestbps", "chol", "thalach"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Distribution of Key Health Metrics", fontsize=16)

    for i, feature in enumerate(features_to_plot):
        row = i // 2
        col = i % 2
        sns.histplot(df[feature], ax=axes[row, col], kde=True, color="teal", bins=15)
        axes[row, col].set_title(f"{feature.capitalize()} Distribution")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_histograms.png", dpi=300)
    plt.close()

    # 3. Correlation Heatmap (Different colormap and styling)
    plt.figure(figsize=(14, 11))
    numeric_df = df.select_dtypes(include=["float64", "int64"])
    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool)) if "numpy" in globals() else None
    import numpy as np

    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        cmap="Spectral",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )

    plt.title("Pearson Correlation Matrix", fontsize=18, pad=20)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/pearson_correlation.png", dpi=300)
    plt.close()

    print(f"Unique EDA plots saved successfully to {output_dir}")


if __name__ == "__main__":
    generate_visualizations()
