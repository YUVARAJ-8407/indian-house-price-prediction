"""Dataset generation, cleaning, splitting, and Scikit-learn preprocessing pipeline."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_FEATURES,
    CITY_LOCATIONS,
    FEATURE_COLUMNS,
    FURNISHING_OPTIONS,
    NUMERICAL_FEATURES,
    PARKING_OPTIONS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SYNTHETIC_DATASET_SIZE,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)

# Realistic base price per sq. ft. (INR) across major Indian residential markets
CITY_BASE_RATE_INR_SQFT: dict[str, float] = {
    "Mumbai": 21000.0,
    "Delhi": 13800.0,
    "Bengaluru": 9800.0,
    "Hyderabad": 8300.0,
    "Pune": 8100.0,
    "Chennai": 7800.0,
    "Kolkata": 6600.0,
    "Ahmedabad": 6200.0,
}

# City market weights reflecting relative residential listing volume
CITY_SAMPLING_WEIGHTS: dict[str, float] = {
    "Bengaluru": 0.18,
    "Mumbai": 0.17,
    "Delhi": 0.14,
    "Hyderabad": 0.13,
    "Pune": 0.12,
    "Chennai": 0.10,
    "Kolkata": 0.08,
    "Ahmedabad": 0.08,
}

# Locality tier multipliers ordered from premium to emerging suburbs per city
LOCALITY_TIER_MULTIPLIERS: list[float] = [1.55, 1.36, 1.18, 1.02, 0.86, 0.72]

FURNISHING_MULTIPLIERS: dict[str, float] = {
    "Unfurnished": 1.00,
    "Semi-Furnished": 1.08,
    "Fully-Furnished": 1.18,
}

PARKING_PREMIUM_INR: dict[str, float] = {
    "Mumbai": 950000.0,
    "Delhi": 750000.0,
    "Bengaluru": 550000.0,
    "Hyderabad": 480000.0,
    "Pune": 450000.0,
    "Chennai": 450000.0,
    "Kolkata": 380000.0,
    "Ahmedabad": 350000.0,
}


def generate_indian_housing_dataset(
    n_samples: int = SYNTHETIC_DATASET_SIZE,
    output_path: Path = RAW_DATA_PATH,
    random_state: int = RANDOM_STATE,
    include_realistic_imperfections: bool = True,
) -> pd.DataFrame:
    """Generate a synthetic Indian residential property dataset and save to CSV.

    Relationships encoded:
    - City-specific base price per square foot and parking premiums.
    - Locality tiers (premium central neighborhoods vs. emerging suburbs).
    - Property area scales with BHK configuration and strongly drives price.
    - Bathrooms, balconies, floor level, furnishing status, and age adjust value.
    - Small proportions of missing values and duplicate rows are injected when
      `include_realistic_imperfections=True` so EDA and preprocessing handle them.
    """
    rng = np.random.default_rng(random_state)

    cities = list(CITY_LOCATIONS.keys())
    city_probs = [CITY_SAMPLING_WEIGHTS[c] for c in cities]

    chosen_cities = rng.choice(cities, size=n_samples, p=city_probs)

    bhk_choices = np.array([1, 2, 3, 4, 5, 6])
    bhk_probs = np.array([0.12, 0.36, 0.33, 0.13, 0.04, 0.02])
    bhks = rng.choice(bhk_choices, size=n_samples, p=bhk_probs)

    area_ranges = {
        1: (440, 780),
        2: (820, 1380),
        3: (1280, 2150),
        4: (1950, 3250),
        5: (2850, 4400),
        6: (3750, 5600),
    }

    records: list[dict] = []
    for i in range(n_samples):
        city = str(chosen_cities[i])
        bhk = int(bhks[i])

        # Select locality; slight tilt toward mid/upper-mid segments
        localities = CITY_LOCATIONS[city]
        loc_idx = int(
            rng.choice(len(localities), p=[0.14, 0.18, 0.20, 0.20, 0.16, 0.12])
        )
        location = localities[loc_idx]
        loc_multiplier = LOCALITY_TIER_MULTIPLIERS[loc_idx]

        # Area depends on BHK and city (Mumbai apartments tend to be slightly more compact)
        low_a, high_a = area_ranges[bhk]
        city_area_factor = 0.88 if city == "Mumbai" else 1.0
        area = float(np.round(rng.uniform(low_a, high_a) * city_area_factor, 0))

        # Bathrooms correlated with BHK
        bath_delta = int(rng.choice([-1, 0, 1], p=[0.18, 0.64, 0.18]))
        bathrooms = int(np.clip(bhk + bath_delta, 1, 6))

        # Balcony count correlated with BHK
        balcony_base = min(bhk, 3)
        balcony_delta = int(rng.choice([-1, 0, 1], p=[0.25, 0.55, 0.20]))
        balcony = int(np.clip(balcony_base + balcony_delta, 0, 4))

        # Property age skewed toward newer/mid-age apartments
        property_age = int(np.clip(np.round(rng.exponential(scale=6.5)), 0, 35))

        # Floor level (higher towers common in Mumbai, Bengaluru, Hyderabad)
        max_floor = 28 if city in {"Mumbai", "Bengaluru", "Hyderabad"} else 18
        floor = int(rng.integers(0, max_floor + 1))

        furnishing = str(
            rng.choice(FURNISHING_OPTIONS, p=[0.35, 0.42, 0.23])
        )
        parking = str(
            rng.choice(PARKING_OPTIONS, p=[0.74 if bhk >= 2 else 0.52, 0.26 if bhk >= 2 else 0.48])
        )

        # Price calculation combining linear and non-linear market dynamics
        base_rate = CITY_BASE_RATE_INR_SQFT[city]
        age_factor = max(0.70, 1.0 - 0.011 * property_age)
        floor_factor = 1.0 + min(floor, 22) * 0.0045
        furnishing_factor = FURNISHING_MULTIPLIERS[furnishing]

        # Config premium for extra bathrooms & balconies and luxury 4+ BHK layouts
        luxury_factor = 1.0 + max(0, bhk - 3) * 0.045
        bathroom_bonus = max(0, bathrooms - bhk) * 180000.0
        balcony_bonus = balcony * 95000.0
        parking_bonus = PARKING_PREMIUM_INR[city] if parking == "Yes" else 0.0

        core_price = (
            area
            * base_rate
            * loc_multiplier
            * age_factor
            * floor_factor
            * furnishing_factor
            * luxury_factor
        ) + bathroom_bonus + balcony_bonus + parking_bonus

        # Realistic market variance (~5.5% std dev)
        noise = float(rng.normal(loc=1.0, scale=0.055))
        price = max(1200000.0, round((core_price * noise) / 10000.0) * 10000.0)

        records.append(
            {
                "City": city,
                "Location": location,
                "Property_Area": area,
                "BHK": bhk,
                "Bathrooms": bathrooms,
                "Balcony": balcony,
                "Property_Age": property_age,
                "Floor": floor,
                "Furnishing_Status": furnishing,
                "Parking": parking,
                "Price": price,
            }
        )

    df = pd.DataFrame(records)

    if include_realistic_imperfections:
        # Inject ~1.2% missing values across non-target attributes
        nullable_cols = [
            "Bathrooms",
            "Balcony",
            "Property_Age",
            "Floor",
            "Furnishing_Status",
            "Parking",
        ]
        for col in nullable_cols:
            mask = rng.random(len(df)) < 0.012
            df.loc[mask, col] = np.nan

        # Append a small number of duplicate records to test deduplication
        dup_indices = rng.choice(len(df), size=min(18, len(df)), replace=False)
        df = pd.concat([df, df.iloc[dup_indices]], ignore_index=True)
        df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_raw_data(filepath: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset from CSV, generating it first if missing."""
    if not filepath.exists():
        return generate_indian_housing_dataset(output_path=filepath)
    return pd.read_csv(filepath)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Perform safe dataset-level cleaning prior to train/test splitting.

    Drops exact duplicate records and rows missing the target (`Price`) or
    required structural keys (`City`, `Location`, `Property_Area`).
    Feature-level imputation is deferred to the Scikit-learn pipeline so that
    statistics are learned strictly on the training split.
    """
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = cleaned.dropna(
        subset=[TARGET_COLUMN, "City", "Location", "Property_Area"]
    ).reset_index(drop=True)
    cleaned = cleaned[cleaned["Property_Area"] > 0].reset_index(drop=True)
    cleaned = cleaned[cleaned[TARGET_COLUMN] > 0].reset_index(drop=True)
    return cleaned


def build_preprocessor() -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer for numerical and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_splits: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split cleaned dataset into stratified (by City) train and test sets."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=df["City"],
    )

    if save_splits:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_df = X_train.copy()
        train_df[TARGET_COLUMN] = y_train
        test_df = X_test.copy()
        test_df[TARGET_COLUMN] = y_test
        train_df.to_csv(TRAIN_DATA_PATH, index=False)
        test_df.to_csv(TEST_DATA_PATH, index=False)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    raw_df = generate_indian_housing_dataset()
    cleaned_df = clean_dataset(raw_df)
    X_tr, X_te, y_tr, y_te = split_dataset(cleaned_df)
    print(f"Generated raw dataset: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    print(f"Cleaned dataset: {cleaned_df.shape[0]} rows")
    print(f"Train split: {X_tr.shape[0]} rows | Test split: {X_te.shape[0]} rows")
    print(f"Saved raw dataset to: {RAW_DATA_PATH}")
