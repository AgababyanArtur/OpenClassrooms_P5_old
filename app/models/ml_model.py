import pickle
from pathlib import Path
import sys

# Définition des chemins
# On remonte de : ml_model.py -> models/ -> app/ -> racine
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "model" / "modele_churn_final.pkl"

print(f"Chargement du modèle depuis : {MODEL_PATH}")

ml_model = None

if not MODEL_PATH.exists():
    print(f"❌ ERREUR CRITIQUE : Le fichier {MODEL_PATH} est introuvable.")
    # Sur Hugging Face, il vaut mieux voir l'erreur dans les logs tout de suite
else:
    try:
        # ✅ CORRECTION : On ouvre le fichier en mode binaire ('rb')
        with open(MODEL_PATH, "rb") as f:
            ml_model = pickle.load(f)
        print("✅ Modèle chargé avec succès dans le module app.models.ml_model")
        
    except Exception as e:
        print(f"❌ ERREUR : Impossible de charger le modèle : {e}")
        # Optionnel : Afficher plus de détails si c'est un problème de version scikit-learn
        print(f"Version Python : {sys.version}")
        ml_model = None
