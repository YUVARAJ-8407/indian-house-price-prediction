# Indian House Price Prediction System

An end-to-end Machine Learning web application that estimates residential property prices across major Indian metropolitan cities using **Scikit-learn**, **FastAPI**, **Joblib**, and **Streamlit**.

---

## 1. Project Overview

The Indian House Price Prediction System combines a reproducible Scikit-learn regression pipeline, a validated REST API backend built with FastAPI, and an interactive Streamlit frontend. Users can enter residential property specifications—such as city, locality, built-up area, BHK configuration, bathrooms, balconies, property age, floor, furnishing status, and parking—and receive an estimated property valuation formatted in Indian Rupees (`₹`, Lakhs/Crores numbering).

> **Important Note on Data Provenance:** This project uses a **synthetically generated** Indian residential property dataset (`data/raw/indian_house_prices.csv`) modeled with realistic city, locality, size, and amenity relationships. Predictions are ML estimates for educational and prototyping use and **do not** represent official market valuations.

---

## 2. Problem Statement

Residential real estate prices in India vary sharply across cities, neighborhoods, apartment configurations, and building amenities. Homebuyers, analysts, and learners often lack transparent, structured tools to explore how these attributes jointly influence property valuations across Indian metros. Building a decoupled ML pipeline + REST API + interactive UI demonstrates how tabular regression models are engineered, evaluated, served, and consumed in production-style Python applications.

---

## 3. Project Objectives

- Generate and explore a structured Indian residential real estate dataset covering 8 major cities and 48 representative localities.
- Perform exploratory data analysis (EDA) with Pandas, NumPy, and Matplotlib to examine distributions, missing values, duplicates, and feature correlations.
- Build a leakage-free Scikit-learn preprocessing pipeline (`ColumnTransformer` + `Pipeline`) handling missing values, numerical scaling, and categorical one-hot encoding.
- Train, cross-validate, and compare three regression algorithms (`Linear Regression`, `Random Forest Regressor`, and `Gradient Boosting Regressor`).
- Persist the best-performing pipeline using `joblib` for reuse without retraining on app startup.
- Expose a Pydantic-validated FastAPI REST service (`GET /`, `GET /health`, `POST /predict`, `GET /model-info`).
- Provide a clean, emoji-free Streamlit frontend communicating exclusively with FastAPI over HTTP.
- Verify endpoint behavior, input validation, and failure handling using `pytest`.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Machine Learning & Data** | Python, Pandas, NumPy, Scikit-learn, Matplotlib, Matplotlib-inline |
| **Model Persistence** | Joblib |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | Streamlit, Requests |
| **Testing** | Pytest, HTTPX |

---

## 5. Directory Structure

```text
indian-house-price-prediction/
│
├── data/
│   ├── raw/
│   │   └── indian_house_prices.csv       # Raw synthetic Indian residential property dataset
│   └── processed/
│       ├── train.csv                     # Stratified 80% training split
│       └── test.csv                      # Stratified 20% holdout test split
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb   # Step-by-step EDA with inline charts & summaries
│
├── models/
│   ├── house_price_model.pkl             # Serialized Scikit-learn preprocessing + regressor pipeline
│   └── model_metadata.json               # Model metrics, comparison table, and dataset provenance
│
├── outputs/                              # Saved EDA and model evaluation plots (.png)
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py             # Synthetic data generator, cleaning, splitting, preprocessor
│   ├── train_model.py                    # Multi-model training, CV, selection, and saving
│   ├── predict.py                        # Inference wrapper, input validation, INR formatting
│   └── evaluation.py                     # Regression metrics and Matplotlib comparison charts
│
├── api/
│   ├── __init__.py
│   └── main.py                           # FastAPI app, Pydantic schemas, and REST endpoints
│
├── streamlit_app/
│   └── app.py                            # Interactive Streamlit web UI
│
├── tests/
│   └── test_api.py                       # Automated API, validation, and failure-mode tests
│
├── config.py                             # Central paths, feature schemas, city/locality definitions
├── requirements.txt                      # Python package dependencies
├── .gitignore                            # Excludes venv, caches, generated artifacts, and logs
└── README.md                             # Project documentation
```

---

## 6. Dataset Description

The dataset stored in `data/raw/indian_house_prices.csv` is **synthetic** and contains **3,218 raw rows** (**3,200 unique records** after removing 18 exact duplicate rows) across 11 columns:

| Feature | Type | Description |
| :--- | :--- | :--- |
| `City` | Categorical | One of 8 Indian cities: `Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Chennai`, `Pune`, `Kolkata`, `Ahmedabad` |
| `Location` | Categorical | Representative neighborhood within the selected city (48 localities total, spanning prime to suburban tiers) |
| `Property_Area` | Numerical | Built-up / super built-up area in square feet |
| `BHK` | Numerical | Number of bedrooms (`1` to `6`) |
| `Bathrooms` | Numerical | Number of bathrooms (`1` to `6`) |
| `Balcony` | Numerical | Number of balconies (`0` to `4`) |
| `Property_Age` | Numerical | Age of the property in years (`0` to `35` in dataset) |
| `Floor` | Numerical | Floor number (`0` to `28` in dataset) |
| `Furnishing_Status` | Categorical | `Unfurnished`, `Semi-Furnished`, or `Fully-Furnished` |
| `Parking` | Categorical | Dedicated parking availability (`Yes` or `No`) |
| `Price` | Target (INR) | Property price in Indian Rupees |

Realistic imperfections (221 missing cells across optional attributes and 18 duplicate rows) are included so that EDA and preprocessing pipelines demonstrate deduplication and training-only imputation.

---

## 7. Machine Learning Workflow

1. **Data Generation & Cleaning (`src/data_preprocessing.py`):** Generates or loads `indian_house_prices.csv`, removes exact duplicate rows, and validates required structural fields.
2. **Stratified Train/Test Split:** Splits the 3,200 cleaned rows stratified by `City` into `2,560` training rows (80%) and `640` test rows (20%) **before** any imputation, scaling, or encoding to prevent data leakage.
3. **Preprocessing Pipeline (`ColumnTransformer`):**
   - **Numerical features:** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
   - **Categorical features:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.
4. **Model Training & Selection (`src/train_model.py`):** Trains all three candidate algorithms inside full `Pipeline` objects, runs 5-fold cross-validation on the training split, evaluates on the holdout test split, and selects the best model by **Test R² Score** (tie-broken by **Test RMSE**).
5. **Serialization:** Saves the complete fitted pipeline (preprocessing + estimator) to `models/house_price_model.pkl` and metrics to `models/model_metadata.json`.

---

## 8. Model Comparison and Evaluation

Evaluated on the 640-property holdout test set (with 5-fold CV on the 2,560-property training set):

| Model | 5-Fold CV R² | Test MAE (INR) | Test RMSE (INR) | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.9624** | **₹17,38,174** | **₹33,88,640** | **0.9637** |
| Random Forest Regressor | 0.9135 | ₹28,34,124 | ₹54,19,554 | 0.9071 |
| Linear Regression | 0.8571 | ₹40,36,787 | ₹75,30,868 | 0.8207 |

**Selected Model:** `Gradient Boosting Regressor` achieves the highest generalization performance (`Test R² = 0.9637`) because it captures non-linear interactions between `City`, `Location`, `Property_Area`, `Property_Age`, and `Furnishing_Status`.

Diagnostic plots saved in `outputs/`:
- `price_distribution.png`
- `average_price_by_city.png`
- `area_vs_price.png`
- `bhk_vs_price.png`
- `correlation_matrix.png`
- `model_comparison.png`
- `actual_vs_predicted.png`

---

## 9. API Documentation

The FastAPI server runs on `http://127.0.0.1:8000` with interactive Swagger documentation at `http://127.0.0.1:8000/docs`.

### Endpoints

- **`GET /`** — Returns API metadata, supported cities, and endpoint list.
- **`GET /health`** — Checks API readiness and confirms whether `models/house_price_model.pkl` is loaded (`200 OK` when ready, `503 Service Unavailable` if the model cannot be loaded).
- **`GET /model-info`** — Returns the selected algorithm name, evaluation metrics, model comparison table, dataset metadata, and supported categorical values.
- **`POST /predict`** — Validates property features with Pydantic and returns the estimated price in INR.

#### Sample `POST /predict` Request

```json
{
  "City": "Bengaluru",
  "Location": "Indiranagar",
  "Property_Area": 1450,
  "BHK": 3,
  "Bathrooms": 2,
  "Balcony": 2,
  "Property_Age": 4,
  "Floor": 5,
  "Furnishing_Status": "Semi-Furnished",
  "Parking": "Yes"
}
```

#### Sample `POST /predict` Response

```json
{
  "predicted_price_inr": 20345120.5,
  "formatted_price": "₹2,03,45,121",
  "currency": "INR",
  "input_features": {
    "City": "Bengaluru",
    "Location": "Indiranagar",
    "Property_Area": 1450.0,
    "BHK": 3,
    "Bathrooms": 2,
    "Balcony": 2,
    "Property_Age": 4.0,
    "Floor": 5,
    "Furnishing_Status": "Semi-Furnished",
    "Parking": "Yes"
  },
  "disclaimer": "This estimate is generated by a machine learning model trained on synthetic residential data and should not be treated as an official market valuation."
}
```

---

## 10. Streamlit Interface Overview

Located in `streamlit_app/app.py`, the Streamlit application provides:
- **Property Details Form:** Dynamic city-to-locality dropdowns and validated numeric/categorical inputs for all 10 features.
- **Estimated Valuation Display:** Prominent INR price card formatted with Indian numbering (`₹XX,XX,XXX`), configuration summary metrics, and an ML estimate disclaimer.
- **Visual Insights:** Matplotlib charts showing average property prices by city, property price distribution, and model benchmark comparison.
- **About the Model:** Live metrics, dataset breakdown, and algorithm comparison fetched from `GET /model-info`.

---

## 11. Installation Instructions (Windows PowerShell)

```powershell
# Navigate to the project directory
cd indian-house-price-prediction

# Create a virtual environment named venv
python -m venv venv

# Activate the virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

---

## 12. How to Generate Data and Train the Model

```powershell
# Step 1: Generate/split dataset
python -m src.data_preprocessing

# Step 2: Train, evaluate, and persist the best model
python -m src.train_model
```

---

## 13. How to Start the FastAPI Backend

```powershell
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` in a browser to explore the interactive OpenAPI documentation.

---

## 14. How to Start the Streamlit Frontend

Open a **second** PowerShell terminal, activate `venv`, and run:

```powershell
.\venv\Scripts\Activate.ps1
streamlit run streamlit_app/app.py
```

---

## 15. Limitations and Future Improvements

### Limitations
- Trained on **synthetic** property data rather than verified government registry or portal transactions.
- Covers 8 major cities and 6 representative localities per city; micro-market nuances (e.g., builder reputation, metro proximity, RERA status, floor-rise premiums per tower) are not modeled.
- Static point-in-time estimates do not incorporate macroeconomic inflation or interest-rate shifts.

### Future Improvements
- Integrate verified real-world housing datasets (e.g., state RERA or curated property transaction archives).
- Add hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) and prediction intervals (quantile regression).
- Add geospatial features (distance to transit, IT corridors, schools) and containerize the API and UI with Docker.
