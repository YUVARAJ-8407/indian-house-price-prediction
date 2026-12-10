"""Central configuration for the Indian House Price Prediction system."""

from pathlib import Path

# Project directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Key file paths
RAW_DATA_PATH: Path = RAW_DATA_DIR / "indian_house_prices.csv"
TRAIN_DATA_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH: Path = PROCESSED_DATA_DIR / "test.csv"
MODEL_PATH: Path = MODELS_DIR / "house_price_model.pkl"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# Reproducibility and split settings
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
SYNTHETIC_DATASET_SIZE: int = 3200

# Feature definitions (shared across ML pipeline, FastAPI, and Streamlit)
CATEGORICAL_FEATURES: list[str] = [
    "City",
    "Location",
    "Furnishing_Status",
    "Parking",
]

NUMERICAL_FEATURES: list[str] = [
    "Property_Area",
    "BHK",
    "Bathrooms",
    "Balcony",
    "Property_Age",
    "Floor",
]

FEATURE_COLUMNS: list[str] = [
    "City",
    "Location",
    "Property_Area",
    "BHK",
    "Bathrooms",
    "Balcony",
    "Property_Age",
    "Floor",
    "Furnishing_Status",
    "Parking",
]

TARGET_COLUMN: str = "Price"

# Categorical domain options
CITY_LOCATIONS: dict[str, list[str]] = {
    "Bengaluru": [
        "Indiranagar",
        "Koramangala",
        "HSR Layout",
        "Whitefield",
        "Electronic City",
        "Yelahanka",
    ],
    "Mumbai": [
        "Lower Parel",
        "Bandra West",
        "Powai",
        "Andheri West",
        "Malad West",
        "Thane West",
    ],
    "Delhi": [
        "Vasant Vihar",
        "Greater Kailash",
        "Saket",
        "Dwarka",
        "Janakpuri",
        "Rohini",
    ],
    "Hyderabad": [
        "Jubilee Hills",
        "Banjara Hills",
        "Gachibowli",
        "HITEC City",
        "Kondapur",
        "Miyapur",
    ],
    "Chennai": [
        "Adyar",
        "T Nagar",
        "Anna Nagar",
        "Velachery",
        "OMR Thoraipakkam",
        "Tambaram",
    ],
    "Pune": [
        "Koregaon Park",
        "Viman Nagar",
        "Baner",
        "Kothrud",
        "Wakad",
        "Hinjewadi",
    ],
    "Kolkata": [
        "Alipore",
        "Ballygunge",
        "Salt Lake",
        "New Town",
        "Rajarhat",
        "Behala",
    ],
    "Ahmedabad": [
        "Bodakdev",
        "Prahlad Nagar",
        "Satellite",
        "SG Highway",
        "Bopal",
        "Nikol",
    ],
}

SUPPORTED_CITIES: list[str] = list(CITY_LOCATIONS.keys())

FURNISHING_OPTIONS: list[str] = [
    "Unfurnished",
    "Semi-Furnished",
    "Fully-Furnished",
]

PARKING_OPTIONS: list[str] = ["Yes", "No"]

# Validation bounds
MIN_AREA_SQFT: float = 200.0
MAX_AREA_SQFT: float = 20000.0
MIN_BHK: int = 1
MAX_BHK: int = 6
MIN_BATHROOMS: int = 1
MAX_BATHROOMS: int = 6
MIN_BALCONY: int = 0
MAX_BALCONY: int = 4
MIN_PROPERTY_AGE: int = 0
MAX_PROPERTY_AGE: int = 100
MIN_FLOOR: int = 0
MAX_FLOOR: int = 80

# Dataset provenance disclosure
DATASET_SOURCE_DESCRIPTION: str = (
    "Synthetic Indian Residential Real Estate Dataset (generated programmatically "
    "with city-level base rates, locality tiers, area, configuration, age, floor, "
    "furnishing, and parking relationships for educational and prototyping use; "
    "not actual market transaction records)."
)

# API defaults
DEFAULT_API_URL: str = "http://127.0.0.1:8000"
