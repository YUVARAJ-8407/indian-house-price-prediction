"""Prediction and Indian currency formatting utilities."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from config import (
    CITY_LOCATIONS,
    FEATURE_COLUMNS,
    FURNISHING_OPTIONS,
    MAX_AREA_SQFT,
    MAX_BALCONY,
    MAX_BATHROOMS,
    MAX_BHK,
    MAX_FLOOR,
    MAX_PROPERTY_AGE,
    MIN_BALCONY,
    MIN_BATHROOMS,
    MIN_BHK,
    MIN_FLOOR,
    MIN_PROPERTY_AGE,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PARKING_OPTIONS,
)


class ModelLoadError(FileNotFoundError):
    """Raised when the serialized model artifact cannot be found or loaded."""


class InvalidInputError(ValueError):
    """Raised when property input values fail domain validation."""


def format_inr(amount: float) -> str:
    """Format a numeric rupee amount using Indian numbering (Lakhs/Crores).

    Examples:
        8500000 -> "₹85,00,000"
        12500000 -> "₹1,25,00,000"
    """
    rounded = int(round(float(amount)))
    sign = "-" if rounded < 0 else ""
    digits = str(abs(rounded))

    if len(digits) <= 3:
        return f"{sign}\u20b9{digits}"

    last_three = digits[-3:]
    remaining = digits[:-3]
    groups: list[str] = []
    while len(remaining) > 2:
        groups.append(remaining[-2:])
        remaining = remaining[:-2]
    if remaining:
        groups.append(remaining)

    formatted_prefix = ",".join(reversed(groups))
    return f"{sign}\u20b9{formatted_prefix},{last_three}"


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the persisted Scikit-learn pipeline using Joblib."""
    if not model_path.exists():
        raise ModelLoadError(
            f"Trained model file not found at '{model_path}'. "
            "Run 'python -m src.train_model' to train and save the model first."
        )
    try:
        return joblib.load(model_path)
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load trained model from '{model_path}': {exc}"
        ) from exc


def load_model_metadata(metadata_path: Path = MODEL_METADATA_PATH) -> dict[str, Any]:
    """Load model metadata and evaluation metrics from JSON."""
    if not metadata_path.exists():
        raise ModelLoadError(
            f"Model metadata file not found at '{metadata_path}'. "
            "Run 'python -m src.train_model' to generate model artifacts."
        )
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_property_input(property_data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a single property input dictionary."""
    missing_fields = [col for col in FEATURE_COLUMNS if col not in property_data or property_data[col] is None]
    if missing_fields:
        raise InvalidInputError(
            f"Missing required property fields: {', '.join(missing_fields)}"
        )

    city = str(property_data["City"]).strip()
    if city not in CITY_LOCATIONS:
        raise InvalidInputError(
            f"Unsupported city '{city}'. Supported cities: {', '.join(CITY_LOCATIONS.keys())}"
        )

    location = str(property_data["Location"]).strip()
    valid_locations = CITY_LOCATIONS[city]
    if location not in valid_locations:
        raise InvalidInputError(
            f"Unsupported location '{location}' for city '{city}'. "
            f"Supported locations: {', '.join(valid_locations)}"
        )

    try:
        area = float(property_data["Property_Area"])
        bhk = int(property_data["BHK"])
        bathrooms = int(property_data["Bathrooms"])
        balcony = int(property_data["Balcony"])
        property_age = float(property_data["Property_Age"])
        floor = int(property_data["Floor"])
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(f"Invalid numeric property value: {exc}") from exc

    if area <= 0 or area > MAX_AREA_SQFT:
        raise InvalidInputError(
            f"Property_Area must be greater than 0 and at most {MAX_AREA_SQFT} sq ft."
        )
    if not (MIN_BHK <= bhk <= MAX_BHK):
        raise InvalidInputError(f"BHK must be between {MIN_BHK} and {MAX_BHK}.")
    if not (MIN_BATHROOMS <= bathrooms <= MAX_BATHROOMS):
        raise InvalidInputError(
            f"Bathrooms must be between {MIN_BATHROOMS} and {MAX_BATHROOMS}."
        )
    if not (MIN_BALCONY <= balcony <= MAX_BALCONY):
        raise InvalidInputError(
            f"Balcony must be between {MIN_BALCONY} and {MAX_BALCONY}."
        )
    if not (MIN_PROPERTY_AGE <= property_age <= MAX_PROPERTY_AGE):
        raise InvalidInputError(
            f"Property_Age must be between {MIN_PROPERTY_AGE} and {MAX_PROPERTY_AGE} years."
        )
    if not (MIN_FLOOR <= floor <= MAX_FLOOR):
        raise InvalidInputError(f"Floor must be between {MIN_FLOOR} and {MAX_FLOOR}.")

    furnishing = str(property_data["Furnishing_Status"]).strip()
    if furnishing not in FURNISHING_OPTIONS:
        raise InvalidInputError(
            f"Invalid Furnishing_Status '{furnishing}'. Must be one of: {', '.join(FURNISHING_OPTIONS)}"
        )

    parking = str(property_data["Parking"]).strip()
    if parking not in PARKING_OPTIONS:
        raise InvalidInputError(
            f"Invalid Parking value '{parking}'. Must be one of: {', '.join(PARKING_OPTIONS)}"
        )

    return {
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
    }


def predict_house_price(
    property_data: dict[str, Any],
    model: Any | None = None,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Validate property details, run the ML pipeline, and return INR price."""
    validated = validate_property_input(property_data)
    pipeline = model if model is not None else load_model(model_path)

    input_df = pd.DataFrame([validated], columns=FEATURE_COLUMNS)
    raw_prediction = float(pipeline.predict(input_df)[0])
    predicted_inr = max(0.0, round(raw_prediction, 2))

    return {
        "predicted_price_inr": predicted_inr,
        "formatted_price": format_inr(predicted_inr),
        "input_summary": validated,
    }
