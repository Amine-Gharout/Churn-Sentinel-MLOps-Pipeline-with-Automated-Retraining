from fastapi import FastAPI
from pydantic import BaseModel, Field
import mlflow
import pandas as pd
from contextlib import asynccontextmanager
import sys
from pathlib import Path
from typing import Literal
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))




@asynccontextmanager
async def lifespan(app:FastAPI):
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    MLFLOW_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(MLFLOW_URI)
    pyfunc_model = mlflow.pyfunc.load_model("models:/churn_classifier@champion")
    threshold = pyfunc_model.metadata.metadata["decision_threshold"]
    app.state.model = pyfunc_model.get_raw_model()  
    app.state.threshold = threshold
    yield


app= FastAPI(lifespan=lifespan)


# No defaults: every field is required, so a missing field -> FastAPI 422.
class ChurnRequest(BaseModel):
    # numeric (NUM_COLS)
    tenure: int = Field(ge=0, le=72)     # months: 0..72 in the dataset
    MonthlyCharges: float = Field(gt=0)  # > 0
    TotalCharges: float = Field(ge=0)    # >= 0: tenure=0 rows are imputed to 0.0

    # binary categoricals (BINARY_CAT_COLS)
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    PhoneService: Literal["No", "Yes"]
    PaperlessBilling: Literal["No", "Yes"]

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
        "Bank transfer (automatic)", "Credit card (automatic)",
        "Electronic check", "Mailed check",
    ]

class ChurnResponse(BaseModel):
    churn_probability: float
    prediction: str
    threshold: float



@app.get('/health')
def health():
    return {'state': 'ok'}
    
@app.post('/predict', response_model=ChurnResponse)
def predict(req: ChurnRequest):
    threshold= app.state.threshold
    # model_dump: instace to dict
    df= pd.DataFrame([req.model_dump()])
    churn_probability= app.state.model.predict_proba(df)[:,1][0]
    pred= (churn_probability >= threshold).astype(int)
    prediction= 'Yes' if pred  else 'No'
    
    return ChurnResponse(churn_probability=churn_probability, prediction=prediction, threshold=threshold)


