import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MLFLOW_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # In Docker: env var = http://mlflow:5000
    # On laptop: no env var -> local SQLite (week 4 still works)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_URI)
    mlflow.set_tracking_uri(tracking_uri)

    pyfunc_model = mlflow.pyfunc.load_model("models:/churn_classifier@champion")
    version = MlflowClient().get_model_version_by_alias("churn_classifier", "champion").version
    logger.info("Loaded churn_classifier v%s (alias @champion)", version)
    threshold = pyfunc_model.metadata.metadata["decision_threshold"]

    app.state.model = pyfunc_model.get_raw_model()
    app.state.threshold = threshold
    yield


app = FastAPI(lifespan=lifespan)


class ChurnRequest(BaseModel):
    # numeric (NUM_COLS)
    tenure: int = Field(ge=0, le=72)
    MonthlyCharges: float = Field(gt=0)
    TotalCharges: float = Field(ge=0)

    # binary categoricals (BINARY_CAT_COLS)
    gender: Literal["Female", "Male"]
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    PhoneService: Literal["No", "Yes"]
    PaperlessBilling: Literal["No", "Yes"]
    SeniorCitizen: Literal[0, 1]

    # multi-class categoricals (MULTI_CAT_COLS)
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "No internet service", "Yes"]
    OnlineBackup: Literal["No", "No internet service", "Yes"]
    DeviceProtection: Literal["No", "No internet service", "Yes"]
    TechSupport: Literal["No", "No internet service", "Yes"]
    StreamingTV: Literal["No", "No internet service", "Yes"]
    StreamingMovies: Literal["No", "No internet service", "Yes"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]


class ChurnResponse(BaseModel):
    churn_probability: float
    prediction: str
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=ChurnResponse)
def predict(req: ChurnRequest):
    df = pd.DataFrame([req.model_dump()])
    churn_probability = float(app.state.model.predict_proba(df)[:, 1][0])
    pred = churn_probability >= app.state.threshold
    prediction = "Yes" if pred else "No"
    return ChurnResponse(
        churn_probability=churn_probability,
        prediction=prediction,
        threshold=float(app.state.threshold),
    )