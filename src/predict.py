import joblib
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_xgb_model.pkl"

COLUMNS = [
    "engine_id", "cycle",
    "setting_1", "setting_2", "setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4",
    "sensor_5", "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_10", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16",
    "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21"
]
FEATURE_COLUMNS = COLUMNS[1:]

model = joblib.load(MODEL_PATH)

def load_dataset(file):
    extension=Path(file.name if hasattr(file,"name") else file).suffix.lower()
    if extension == ".csv":
        data = pd.read_csv(file)
        if set(data.columns) != set(COLUMNS):
            raise ValueError("CSV columns do not match NASA FD001 format.")
        data = data[COLUMNS]

    elif extension == ".txt":
        data = pd.read_csv(
            file,
            sep=r"\s+",
            header=None
        )
        if data.shape[1] != len(COLUMNS):
            raise ValueError("TXT file must contain exactly 26 columns.")
        data.columns = COLUMNS

    else:
        raise ValueError("Only CSV and TXT files are supported.")
    return data

def validate_dataset(data):

    if data.empty:
        raise ValueError("Uploaded dataset is empty.")
    data = data.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Dataset contains missing or infinite values.")

    if (data["engine_id"] <= 0).any():
        raise ValueError("Engine IDs must be positive.")

    if (data["cycle"] <= 0).any():
        raise ValueError("Cycle values must be positive.")

    # Check duplicate engine-cycle records
    if data.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records found.")

    return data

def predict_rul(data):

    # Extract latest cycle for each engine
    latest_data = (
        data.loc[data.groupby("engine_id")["cycle"].idxmax()]
        .sort_values("engine_id")
        .copy()
    )

    # Keep engine IDs
    engine_ids = latest_data["engine_id"].values

    # Select model features
    X = latest_data[FEATURE_COLUMNS]

    # Generate predictions
    predictions = model.predict(X)

    # Create results
    results = pd.DataFrame({
        "engine_id": engine_ids,
        "latest_cycle": latest_data["cycle"].values,
        "predicted_RUL": predictions
    })

    # RUL cannot be negative
    results["predicted_RUL"] = results["predicted_RUL"].clip(lower=0)

    return results

def run_prediction(file):

    data = load_dataset(file)

    data = validate_dataset(data)

    results = predict_rul(data)

    return results