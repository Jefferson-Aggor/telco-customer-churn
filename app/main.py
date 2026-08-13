import joblib
from fastapi import FastAPI, HTTPException

from app.schemas import Customer, Prediction
from app.features import build_features

from pathlib import Path
from contextlib import asynccontextmanager

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "model.pkl"
bundle = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle.update(joblib.load(MODEL_PATH))
    yield
    bundle.clear()


app = FastAPI(lifespan=lifespan)



@app.get('/')
def root():
    return {'message': 'ok'}

@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    if not bundle:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = build_features(customer.model_dump(), bundle["columns"])

    proba = float(bundle["model"].predict_proba(X)[0, 1])
    threshold = bundle["threshold"]

    return Prediction(
        churn_probability=round(proba, 4),
        churn_prediction=int(proba >= threshold),
        threshold=threshold,
    )
