"""Model training, comparison, selection, and artifact persistence."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from config import (
    DATASET_SOURCE_DESCRIPTION,
    FEATURE_COLUMNS,
    MODELS_DIR,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)
from src.data_preprocessing import (
    build_preprocessor,
    clean_dataset,
    load_raw_data,
    split_dataset,
)
from src.evaluation import (
    compute_regression_metrics,
    format_metrics_table,
    plot_actual_vs_predicted,
    plot_model_comparison,
)


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return candidate regression estimators for Indian house price prediction."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=18,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=250,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.9,
            random_state=random_state,
        ),
    }


def train_and_evaluate_models(
    raw_data_path: Path = RAW_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> dict[str, Any]:
    """Run full preprocessing, model training, evaluation, and artifact saving."""
    raw_df = load_raw_data(raw_data_path)
    cleaned_df = clean_dataset(raw_df)

    X_train, X_test, y_train, y_test = split_dataset(cleaned_df, save_splits=True)

    candidates = get_candidate_models()
    evaluation_rows: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, Any] = {}

    for model_name, estimator in candidates.items():
        # Fresh preprocessor per pipeline ensures strict fit only on X_train
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)

        train_preds = pipeline.predict(X_train)
        test_preds = pipeline.predict(X_test)

        train_metrics = compute_regression_metrics(y_train, train_preds)
        test_metrics = compute_regression_metrics(y_test, test_preds)

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="r2",
            n_jobs=-1,
        )

        evaluation_rows.append(
            {
                "Model": model_name,
                "Train_MAE": train_metrics["MAE"],
                "Train_RMSE": train_metrics["RMSE"],
                "Train_R2": train_metrics["R2"],
                "CV_R2_Mean": round(float(cv_scores.mean()), 4),
                "Test_MAE": test_metrics["MAE"],
                "Test_MSE": test_metrics["MSE"],
                "Test_RMSE": test_metrics["RMSE"],
                "Test_R2": test_metrics["R2"],
            }
        )
        trained_pipelines[model_name] = pipeline
        test_predictions[model_name] = test_preds

    comparison_df = format_metrics_table(evaluation_rows)

    # Select best model strictly based on generalization (Test R2, tie-break Test RMSE)
    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_pipeline = trained_pipelines[best_model_name]
    best_test_preds = test_predictions[best_model_name]

    # Save fitted pipeline
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    # Save diagnostic plots
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_plot_path = plot_model_comparison(comparison_df)
    scatter_plot_path = plot_actual_vs_predicted(
        y_test, best_test_preds, best_model_name
    )

    # Save model metadata and evaluation report
    metadata: dict[str, Any] = {
        "best_model_name": best_model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_criterion": "Highest Test R2 Score (with lowest Test RMSE tie-breaker)",
        "metrics": {
            "MAE": float(best_row["Test_MAE"]),
            "MSE": float(best_row["Test_MSE"]),
            "RMSE": float(best_row["Test_RMSE"]),
            "R2": float(best_row["Test_R2"]),
            "CV_R2_Mean": float(best_row["CV_R2_Mean"]),
        },
        "model_comparison": comparison_df.to_dict(orient="records"),
        "dataset_info": {
            "raw_rows": int(raw_df.shape[0]),
            "cleaned_rows": int(cleaned_df.shape[0]),
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
            "cities": sorted(cleaned_df["City"].unique().tolist()),
            "is_synthetic": True,
            "source_description": DATASET_SOURCE_DESCRIPTION,
        },
        "artifacts": {
            "model_path": str(model_path),
            "comparison_plot": str(comparison_plot_path),
            "actual_vs_predicted_plot": str(scatter_plot_path),
        },
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    summary = train_and_evaluate_models()
    print("\n=== Model Evaluation Comparison ===")
    comparison_table = pd.DataFrame(summary["model_comparison"])
    print(comparison_table.to_string(index=False))
    print(f"\nSelected Best Model: {summary['best_model_name']}")
    print(f"Test Metrics: {summary['metrics']}")
    print(f"Saved model pipeline to: {MODEL_PATH}")
    print(f"Saved model metadata to: {MODEL_METADATA_PATH}")
