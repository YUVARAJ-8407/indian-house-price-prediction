"""FastAPI backend for the Indian House Price Prediction system."""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from config import (
    CITY_LOCATIONS,
    DATASET_SOURCE_DESCRIPTION,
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
    SUPPORTED_CITIES,
)
from src.predict import (
    InvalidInputError,
    ModelLoadError,
    load_model,
    load_model_metadata,
    predict_house_price,
)


class PropertyInput(BaseModel):
    """Validated input schema for residential property price prediction."""

    City: str = Field(..., description="Indian city name", examples=["Bengaluru"])
    Location: str = Field(..., description="Locality within the selected city", examples=["Indiranagar"])
    Property_Area: float = Field(
        ...,
        gt=0,
        le=MAX_AREA_SQFT,
        description="Built-up/super built-up area in square feet",
        examples=[1450.0],
    )
    BHK: int = Field(..., ge=MIN_BHK, le=MAX_BHK, description="Number of bedrooms", examples=[3])
    Bathrooms: int = Field(..., ge=MIN_BATHROOMS, le=MAX_BATHROOMS, description="Number of bathrooms", examples=[2])
    Balcony: int = Field(..., ge=MIN_BALCONY, le=MAX_BALCONY, description="Number of balconies", examples=[2])
    Property_Age: float = Field(
        ...,
        ge=MIN_PROPERTY_AGE,
        le=MAX_PROPERTY_AGE,
        description="Age of the property in years",
        examples=[4],
    )
    Floor: int = Field(..., ge=MIN_FLOOR, le=MAX_FLOOR, description="Floor number", examples=[5])
    Furnishing_Status: str = Field(
        ...,
        description="Furnishing category",
        examples=["Semi-Furnished"],
    )
    Parking: str = Field(..., description="Dedicated parking availability", examples=["Yes"])

    @field_validator("City")
    @classmethod
    def validate_city(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in SUPPORTED_CITIES:
            raise ValueError(
                f"Unsupported city '{cleaned}'. Choose from: {', '.join(SUPPORTED_CITIES)}"
            )
        return cleaned

    @field_validator("Furnishing_Status")
    @classmethod
    def validate_furnishing(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in FURNISHING_OPTIONS:
            raise ValueError(
                f"Invalid Furnishing_Status '{cleaned}'. Choose from: {', '.join(FURNISHING_OPTIONS)}"
            )
        return cleaned

    @field_validator("Parking")
    @classmethod
    def validate_parking(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in PARKING_OPTIONS:
            raise ValueError(
                f"Invalid Parking '{cleaned}'. Choose from: {', '.join(PARKING_OPTIONS)}"
            )
        return cleaned

    @model_validator(mode="after")
    def validate_location_for_city(self) -> "PropertyInput":
        valid_locations = CITY_LOCATIONS.get(self.City, [])
        cleaned_location = self.Location.strip()
        if cleaned_location not in valid_locations:
            raise ValueError(
                f"Unsupported location '{cleaned_location}' for {self.City}. "
                f"Choose from: {', '.join(valid_locations)}"
            )
        self.Location = cleaned_location
        return self


class PredictionResponse(BaseModel):
    """Structured prediction response in INR."""

    predicted_price_inr: float
    formatted_price: str
    currency: str = "INR"
    input_features: dict[str, Any]
    disclaimer: str


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Attempt to preload model and metadata on startup."""
    application.state.model = None
    application.state.model_error = None
    try:
        application.state.model = load_model(MODEL_PATH)
    except ModelLoadError as exc:
        application.state.model_error = str(exc)
    yield


app = FastAPI(
    title="Indian House Price Prediction API",
    description=(
        "REST API for estimating residential property prices across major Indian "
        "cities using a trained Scikit-learn ML pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_or_load_model() -> Any:
    """Return cached model or attempt loading from disk."""
    cached = getattr(app.state, "model", None)
    if cached is not None:
        return cached

    model = load_model(MODEL_PATH)
    app.state.model = model
    app.state.model_error = None
    return model


@app.get("/", tags=["General"])
def read_root() -> dict[str, Any]:
    """Return API overview and available endpoints."""
    return {
        "name": "Indian House Price Prediction API",
        "version": "1.0.0",
        "message": "Welcome to the Indian House Price Prediction REST API.",
        "docs_url": "/docs",
        "endpoints": {
            "health": "GET /health",
            "predict": "POST /predict",
            "model_info": "GET /model-info",
        },
        "supported_cities": SUPPORTED_CITIES,
    }


@app.get("/health", tags=["Health"])
def health_check() -> JSONResponse:
    """Verify API availability and whether the ML model is loaded."""
    try:
        _get_or_load_model()
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "healthy",
                "model_loaded": True,
                "model_path": str(MODEL_PATH),
            },
        )
    except ModelLoadError as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "model_loaded": False,
                "detail": str(exc),
            },
        )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_price(payload: PropertyInput) -> PredictionResponse:
    """Predict residential property price in INR from validated property features."""
    try:
        model = _get_or_load_model()
    except ModelLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    try:
        result = predict_house_price(payload.model_dump(), model=model)
    except InvalidInputError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed unexpectedly: {exc}",
        ) from exc

    return PredictionResponse(
        predicted_price_inr=result["predicted_price_inr"],
        formatted_price=result["formatted_price"],
        currency="INR",
        input_features=result["input_summary"],
        disclaimer=(
            "This estimate is generated by a machine learning model trained on "
            "synthetic residential data and should not be treated as an official "
            "market valuation."
        ),
    )


@app.get("/model-info", tags=["Model"])
def get_model_info() -> dict[str, Any]:
    """Return metadata, evaluation metrics, and supported schema options."""
    try:
        _get_or_load_model()
        metadata = load_model_metadata(MODEL_METADATA_PATH)
    except ModelLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return {
        "best_model_name": metadata.get("best_model_name"),
        "trained_at_utc": metadata.get("trained_at_utc"),
        "selection_criterion": metadata.get("selection_criterion"),
        "metrics": metadata.get("metrics"),
        "model_comparison": metadata.get("model_comparison"),
        "dataset_info": metadata.get("dataset_info", {
            "is_synthetic": True,
            "source_description": DATASET_SOURCE_DESCRIPTION,
        }),
        "supported_cities": SUPPORTED_CITIES,
        "city_locations": CITY_LOCATIONS,
        "furnishing_options": FURNISHING_OPTIONS,
        "parking_options": PARKING_OPTIONS,
    }
