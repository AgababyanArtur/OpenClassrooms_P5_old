import uvicorn
import pandas as pd
import datetime
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy.orm import Session

# Imports de ta base de données
from database import SessionLocal, PredictionLog

# --- ARCHITECTURE MODULAIRE ---
# On importe le modèle ET le seuil personnalisé depuis le chargeur
# (Assure-toi que app/models/ml_model.py exporte bien ces deux variables)
try:
    from app.models.ml_model import ml_model, churn_threshold
except ImportError:
    # Fallback au cas où ml_model.py n'est pas encore mis à jour
    from app.models.ml_model import ml_model

    churn_threshold = 0.5

# ==========================================
# 1. Configuration de l'API
# ==========================================

description = """
API de prédiction de churn (départ) des employés. 🚀

Cette API permet d'estimer la probabilité de départ d'un collaborateur
et enregistre chaque prédiction dans PostgreSQL pour la traçabilité.
"""

app = FastAPI(
    title="Projet 5 : API Churn Prediction",
    description=description,
    version="2.1.0",
)


# Dépendance pour la base de données
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ==========================================
# 2. Schéma de Données (Pydantic V2)
# ==========================================


class InputData(BaseModel):
    """Schéma des caractéristiques employé attendues par le modèle."""

    # Utilisation de json_schema_extra pour éviter les deprecation warnings
    ratio_surcharge_anciennete: float = Field(..., json_schema_extra={"example": 0.14})
    nombre_participation_pee: int = Field(..., json_schema_extra={"example": 0})
    departement_consulting: float = Field(..., json_schema_extra={"example": 0.0})
    age: int = Field(..., ge=18, le=100, json_schema_extra={"example": 41})
    poste_consultant: float = Field(..., json_schema_extra={"example": 0.0})
    tension_salaire: float = Field(..., json_schema_extra={"example": 0.0003})
    statut_marital_marie: float = Field(..., json_schema_extra={"example": 0.0})
    annees_dans_l_entreprise: int = Field(..., ge=0, json_schema_extra={"example": 2})
    satisfaction_globale_moyenne: float = Field(..., json_schema_extra={"example": 2.0})
    satisfaction_employee_nature_travail: int = Field(
        ..., json_schema_extra={"example": 1}
    )

    # Nouvelle syntaxe Pydantic V2 pour la config
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "ratio_surcharge_anciennete": 0.14,
                "nombre_participation_pee": 0,
                "departement_consulting": 0.0,
                "age": 41,
                "poste_consultant": 0.0,
                "tension_salaire": 0.0003,
                "statut_marital_marie": 0.0,
                "annees_dans_l_entreprise": 2,
                "satisfaction_globale_moyenne": 2.0,
                "satisfaction_employee_nature_travail": 1,
            }
        }
    )


# ==========================================
# 3. Routes de l'API
# ==========================================


@app.get("/")
def home():
    """Vérification de l'état de l'API et du chargement du modèle."""
    return {
        "status": "online",
        "model_loaded": ml_model is not None,
        "threshold_configured": churn_threshold,
        "message": "API connectée à PostgreSQL !",
    }


@app.post("/predict", tags=["ML Prediction"])
def predict(input_data: InputData, db: Session = Depends(get_db)):
    """Effectue une prédiction et l'enregistre en BDD."""

    # Sécurité : Vérifier que le module a bien chargé le modèle
    if ml_model is None:
        raise HTTPException(
            status_code=500, detail="Erreur interne : Le modèle n'a pas pu être chargé."
        )

    try:
        # 1. Préparation des données pour le modèle
        data_dict = input_data.model_dump()  # model_dump() remplace dict() en V2
        df = pd.DataFrame([data_dict])

        # Mapping des colonnes (doit correspondre à l'entraînement)
        rename_mapping = {
            "statut_marital_marie": "statut_marital_Marié(e)",
            "departement_consulting": "departement_Consulting",
            "poste_consultant": "poste_Consultant",
        }
        df = df.rename(columns=rename_mapping)

        # Ordre strict des colonnes (Indispensable pour sklearn)
        expected_columns = [
            "ratio_surcharge_anciennete",
            "nombre_participation_pee",
            "departement_Consulting",
            "age",
            "poste_Consultant",
            "tension_salaire",
            "statut_marital_Marié(e)",
            "annees_dans_l_entreprise",
            "satisfaction_globale_moyenne",
            "satisfaction_employee_nature_travail",
        ]

        # Vérification silencieuse de l'ordre (évite les warnings)
        df = df[expected_columns]

        # 2. Inférence (Prédiction) avec SEUIL PERSONNALISÉ
        # On calcule d'abord la probabilité
        proba_val = None
        prediction_val = 0

        if hasattr(ml_model, "predict_proba"):
            # predict_proba renvoie [[prob_0, prob_1]] -> on prend prob_1
            proba_val = float(ml_model.predict_proba(df)[0][1])

            # Application du seuil métier (0.235 par défaut selon ton pickle)
            # Si probabilité > seuil => Churn (1), sinon Non-Churn (0)
            prediction_val = 1 if proba_val >= churn_threshold else 0
        else:
            # Fallback si le modèle ne supporte pas les probabilités
            prediction_val = int(ml_model.predict(df)[0])
            proba_val = None

        # 3. 💾 Logging en Base de Données
        log_entry = PredictionLog(
            timestamp=datetime.datetime.now(),
            inputs=data_dict,
            prediction=prediction_val,
            probability=proba_val,
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)

        return {
            "prediction": prediction_val,
            "probability": proba_val,
            "threshold_used": churn_threshold,
            "log_id": log_entry.id,
        }

    except Exception as e:
        db.rollback()
        # On loggue l'erreur pour aider au debug
        print(f"❌ Erreur API : {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Erreur lors de la prédiction : {str(e)}"
        )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
