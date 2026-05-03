from pathlib import Path
import os

BASE_DIR         = Path(os.environ.get("LAKEHOUSE_BASE", "data"))
RAW_DATA_DIR     = Path(os.environ.get("RAW_DATA_DIR",   "data/raw"))

BRONZE_PATH      = str(BASE_DIR / "bronze" / "flights")
SILVER_PATH      = str(BASE_DIR / "silver" / "flights")
GOLD_AGG_PATH    = str(BASE_DIR / "gold"   / "delay_aggregates")
GOLD_FEAT_PATH   = str(BASE_DIR / "gold"   / "ml_features")

MLFLOW_URI           = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////app/mlflow_store/mlflow.db")
MLFLOW_ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT", "/app/mlflow_store/artifacts")
MLFLOW_EXPERIMENT    = "flight-delay-prediction"

DELAY_THRESHOLD_MIN    = 15    # is_delayed = ArrDelay > 15 min
RANDOM_SEED            = 42
TEST_SIZE              = 0.20
VACUUM_RETENTION_HOURS = 168   # 7 days

SILVER_KEEP_COLS = [
    "flight_key",
    "FlightDate", "year", "month",
    "IATA_Code_Operating_Airline",
    "Flight_Number_Operating_Airline",
    "Origin", "Dest",
    "CRSDepTime",
    "CRSArrTime", "ArrDelay",
    "Cancelled", "Diverted",
    "CRSElapsedTime", "Distance",
    "CarrierDelay", "WeatherDelay", "NASDelay",
    "hour", "day_of_week", "day_of_week_num",
    "season", "route",
]

FEATURE_COLS = [
    "IATA_Code_Operating_Airline", "Origin", "Dest",
    "hour", "day_of_week_num", "month",
    "season", "route",
    "Distance", "CRSElapsedTime",
]
TARGET_REG = "ArrDelay"
TARGET_CLF = "is_delayed"