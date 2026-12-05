
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib
from pathlib import Path

# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API for predicting customer churn",
    version="1.0.0"
)

# Load trained model
MODEL_PATH = Path("artifacts/churn_pipeline.joblib")
model = joblib.load(MODEL_PATH)

# Selected classification threshold
THRESHOLD = 0.55


# Define input schema with numeric validation
class CustomerData(BaseModel):
    SeniorCitizen: int = Field(ge=0, le=1)
    tenure: int = Field(ge=0, le=72)
    MonthlyCharges: float = Field(ge=0, le=200)
    TotalCharges: float = Field(ge=0, le=10000)

    gender: Literal["Male", "Female"]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):
    try:
        customer_data = pd.DataFrame([customer.model_dump()])

        probability = float(model.predict_proba(customer_data)[0][1])
        prediction = int(probability >= THRESHOLD)

        return {
            "churn_prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": round(probability, 4),
            "classification_threshold": THRESHOLD
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error."
        )
