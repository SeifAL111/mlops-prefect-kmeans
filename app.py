import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_pipeline import load_model, prepare_data

MODEL_PATH = "kmeans_model.joblib"
DATA_PATH = "adult.data"

app = FastAPI(
    title="K-Means Adult Clustering API",
    description="Service REST pour prédire le cluster K-Means à partir des caractéristiques Adult.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_, scaler = prepare_data(DATA_PATH)
model = load_model(MODEL_PATH)


class AdultFeatures(BaseModel):
    age: float = Field(..., ge=0, description="Âge de l'individu")
    education_num: float = Field(..., ge=0, description="Niveau d'éducation numérique")
    capital_gain: float = Field(..., ge=0, description="Gain en capital")
    capital_loss: float = Field(..., ge=0, description="Perte en capital")
    hours_per_week: float = Field(
        ..., ge=0, description="Heures travaillées par semaine"
    )


def predict_cluster(features: AdultFeatures) -> int:
    """Transforme les caractéristiques et retourne l'identifiant du cluster prédit."""
    raw_input = np.array(
        [
            [
                features.age,
                features.education_num,
                features.capital_gain,
                features.capital_loss,
                features.hours_per_week,
            ]
        ],
        dtype=float,
    )
    scaled_input = scaler.transform(raw_input)
    cluster = int(model.predict(scaled_input)[0])
    return cluster


@app.post("/predict")
def predict(features: AdultFeatures) -> dict:
    try:
        cluster = predict_cluster(features)
        return {"cluster": cluster}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc