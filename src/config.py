from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Model directory
MODEL_DIR = BASE_DIR / "models"

# Default stock configuration
DEFAULT_TICKER = "RELIANCE.NS"
START_DATE = "2015-01-01"
END_DATE = None