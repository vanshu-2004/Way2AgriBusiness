
from fastapi import FastAPI, HTTPException
from pathlib import Path
import joblib

app = FastAPI(
    title="Price Forecasting API",
    description="API for predicting average monthly prices",
    version="1.0"
)

# Locate the trained model file
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "final_model.joblib"

# Load the saved model
saved_model = joblib.load(MODEL_PATH)

model = saved_model["model_object"]
model_name = saved_model["model_name"]


@app.get("/")
def home():
    return {
        "message": "Price Forecasting API is running!",
        "model": model_name
    }


@app.get("/forecast")
def get_forecast():
    try:
        predictions = model.forecast(12)

        forecast_data = []

        for date, price in predictions.items():
            forecast_data.append({
                "date": date.strftime("%Y-%m"),
                "predicted_price": round(float(price), 2)
            })

        return {
            "model": model_name,
            "forecast": forecast_data
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
