"""Model evaluation metrics, comparison tables, and Matplotlib diagnostics."""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUTS_DIR


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 Score for regression predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
    }


def format_metrics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert model evaluation results into a sorted comparison DataFrame."""
    df = pd.DataFrame(results)
    if "Test_R2" in df.columns:
        df = df.sort_values(by=["Test_R2", "Test_RMSE"], ascending=[False, True])
    return df.reset_index(drop=True)


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path = OUTPUTS_DIR / "model_comparison.png",
) -> Path:
    """Plot RMSE (in Lakhs INR) and Test R2 Score across candidate models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    models = comparison_df["Model"].tolist()
    test_rmse_lakhs = (comparison_df["Test_RMSE"] / 1e5).tolist()
    test_mae_lakhs = (comparison_df["Test_MAE"] / 1e5).tolist()
    test_r2 = comparison_df["Test_R2"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#1E3A5F", "#2E7D6B", "#C67D30"][: len(models)]

    # Panel 1: Error comparison (MAE & RMSE in Lakhs INR)
    x = np.arange(len(models))
    width = 0.35
    bars1 = axes[0].bar(x - width / 2, test_mae_lakhs, width, label="Test MAE", color="#4A7C9B")
    bars2 = axes[0].bar(x + width / 2, test_rmse_lakhs, width, label="Test RMSE", color="#1E3A5F")
    axes[0].set_title("Model Error Comparison (Lower is Better)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Error (Lakhs INR)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=12, ha="right")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Panel 2: R2 Score comparison
    bars3 = axes[1].bar(models, test_r2, color=colors, width=0.5)
    axes[1].set_title("Model R2 Score Comparison (Higher is Better)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Test R2 Score")
    axes[1].set_ylim(0, 1.08)
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    for bar in bars3:
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_actual_vs_predicted(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path = OUTPUTS_DIR / "actual_vs_predicted.png",
) -> Path:
    """Plot Actual vs Predicted property prices (in Lakhs INR) for the selected model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    actual_lakhs = np.asarray(y_true, dtype=float) / 1e5
    pred_lakhs = np.asarray(y_pred, dtype=float) / 1e5

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(actual_lakhs, pred_lakhs, alpha=0.45, color="#1E3A5F", edgecolors="none", s=22)

    min_val = min(actual_lakhs.min(), pred_lakhs.min())
    max_val = max(actual_lakhs.max(), pred_lakhs.max())
    ax.plot([min_val, max_val], [min_val, max_val], color="#B84A39", linestyle="--", linewidth=1.8, label="Ideal Fit (y = x)")

    ax.set_title(f"Actual vs. Predicted Prices ({model_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual Price (Lakhs INR)")
    ax.set_ylabel("Predicted Price (Lakhs INR)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
