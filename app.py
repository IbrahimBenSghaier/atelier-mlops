import os
import hmac
import hashlib

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from prefect.deployments import run_deployment

from model_pipeline import load_model, predict

# --------------------------------------------------
# CHARGEMENT DU MODELE
# --------------------------------------------------

MODEL_PATH = "model.joblib"

model = load_model(MODEL_PATH)

app = FastAPI(
    title="Churn Prediction API",
    description="API de prédiction et de déclenchement MLOps",
    version="1.1.0",
)


# --------------------------------------------------
# PREDICTION - ATELIER 4
# --------------------------------------------------


class ChurnFeatures(BaseModel):
    CreditScore: int = Field(ge=300, le=900, description="Score de crédit")
    Gender: int = Field(ge=0, le=1, description="0 = Female, 1 = Male")
    Age: int = Field(ge=18, le=100, description="Âge du client")
    Tenure: int = Field(ge=0, le=10, description="Ancienneté (années)")
    Balance: float = Field(ge=0, description="Solde du compte")
    NumOfProducts: int = Field(ge=1, le=4, description="Nombre de produits")
    HasCrCard: int = Field(ge=0, le=1, description="Possède une carte de crédit")
    IsActiveMember: int = Field(ge=0, le=1, description="Membre actif")
    EstimatedSalary: float = Field(ge=0, description="Salaire estimé")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "CreditScore": 619,
                    "Gender": 0,
                    "Age": 42,
                    "Tenure": 2,
                    "Balance": 0.0,
                    "NumOfProducts": 1,
                    "HasCrCard": 1,
                    "IsActiveMember": 1,
                    "EstimatedSalary": 101348.88,
                }
            ]
        }
    }


@app.post("/predict")
def predict_endpoint(data: ChurnFeatures):

    features = data.model_dump()

    try:
        result = predict(model, features)
        return {"prediction": int(result)}

    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur pendant la prédiction : {str(exc)}"
        ) from exc


# --------------------------------------------------
# VERIFICATION DE LA SIGNATURE GITHUB
# --------------------------------------------------


def verify_github_signature(body: bytes, signature: str | None):

    secret = os.getenv("GITHUB_WEBHOOK_SECRET")

    if not secret:
        raise HTTPException(
            status_code=503, detail="GITHUB_WEBHOOK_SECRET n'est pas configuré"
        )

    if not signature:
        raise HTTPException(status_code=403, detail="Signature GitHub manquante")

    expected_signature = (
        "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    )

    if not hmac.compare_digest(expected_signature, signature):
        raise HTTPException(status_code=403, detail="Signature GitHub invalide")


# --------------------------------------------------
# WEBHOOK GITHUB
# --------------------------------------------------


@app.post("/webhook")
async def github_webhook(request: Request):

    body = await request.body()

    signature = request.headers.get("X-Hub-Signature-256")

    # Vérifier l'authenticité de la requête
    verify_github_signature(body, signature)

    event = request.headers.get("X-GitHub-Event")

    # Réponse au test initial de GitHub
    if event == "ping":
        return {"message": "GitHub webhook connected successfully"}

    # Accepter uniquement les événements push
    if event != "push":
        return {"message": "Event ignored"}

    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Payload JSON invalide") from exc

    # Vérifier le dépôt
    repository = payload.get("repository", {}).get("full_name")

    if repository != "IbrahimBenSghaier/atelier-mlops":
        raise HTTPException(status_code=403, detail="Repository non autorisé")

    # Accepter uniquement les push sur main
    if payload.get("ref") != "refs/heads/main":
        return {"message": "Push ignored: not main branch"}

    # Déclencher le déploiement Prefect
    try:
        flow_run = await run_deployment(
            name="all/all-daily", timeout=0, as_subflow=False, tags=["github-webhook"]
        )

        return {
            "message": "Prefect pipeline triggered successfully",
            "deployment": "all/all-daily",
            "flow_run_id": str(flow_run.id),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Impossible de déclencher Prefect : {str(exc)}"
        ) from exc


# --------------------------------------------------
# VERIFICATION DE L'API
# --------------------------------------------------


@app.get("/health")
def health():
    return {"status": "OK", "model_loaded": model is not None}
