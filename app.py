"""
Atelier 4 - Exposition de la fonction predict() via FastAPI.

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive :
    http://127.0.0.1:8000/docs
"""

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="API de prédiction - Adult",
    description="Expose la fonction predict() du modèle entraîné.",
    version="1.0",
    docs_url=None,  # page /docs personnalisée ci-dessous
)

# Fichiers Swagger servis en local : la documentation marche sans internet
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/docs", include_in_schema=False)
def custom_docs():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title,
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
    )

# Chargement du modèle une seule fois, au démarrage de l'API
try:
    model = load_model(MODEL_PATH)
    MODEL_ERROR = None
except Exception as exc:  # modèle absent ou corrompu
    model = None
    MODEL_ERROR = str(exc)


class PredictionRequest(BaseModel):
    """Caractéristiques d'une personne (mêmes colonnes que adult.csv, sans la cible)."""

    features: Dict[str, Any] = Field(
        ...,
        json_schema_extra={
            "example": {
                "age": 39,
                "workclass": "State-gov",
                "fnlwgt": 77516,
                "education": "Bachelors",
                "education.num": 13,
                "marital.status": "Never-married",
                "occupation": "Adm-clerical",
                "relationship": "Not-in-family",
                "race": "White",
                "sex": "Male",
                "capital.gain": 2174,
                "capital.loss": 0,
                "hours.per.week": 40,
                "native.country": "United-States",
            }
        },
    )


class PredictionResponse(BaseModel):
    prediction: Any


@app.get("/")
def root():
    return {"message": "API de prédiction opérationnelle. Voir /docs"}


@app.get("/health")
def health():
    """Vérifie que l'API tourne et que le modèle est chargé."""
    return {"status": "ok", "model_loaded": model is not None, "error": MODEL_ERROR}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(request: PredictionRequest):
    """Retourne la prédiction du modèle pour les caractéristiques envoyées."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle non chargé depuis {MODEL_PATH} : {MODEL_ERROR}",
        )
    if not request.features:
        raise HTTPException(status_code=422, detail="Aucune caractéristique fournie.")
    try:
        result = predict(model, request.features)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {exc}")
    # Conversion des types numpy en types Python pour la réponse JSON
    if hasattr(result, "item"):
        result = result.item()
    return {"prediction": result}
