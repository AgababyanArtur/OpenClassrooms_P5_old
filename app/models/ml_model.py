import pickle
from pathlib import Path

# Définition des chemins
# On remonte de : ml_model.py -> models/ -> app/ -> racine
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "model" / "modele_churn_final.pkl"

print(f"🔍 Recherche du modèle ici : {MODEL_PATH}")

ml_model = None

# Vérification de l'existence du fichier
if not MODEL_PATH.exists():
    # Si le modèle n'est pas là, l'app ne doit pas démarrer.
    raise FileNotFoundError(
        f"🚨 CRITIQUE : Le fichier modèle est introuvable : {MODEL_PATH}"
    )

try:
    # Utilisation correcte de pickle avec 'with open' en mode lecture binaire ('rb')
    with open(MODEL_PATH, "rb") as f:
        ml_model = pickle.load(f)
    print("✅ Modèle chargé avec succès !")
except Exception as e:
    raise RuntimeError(f"🚨 CRITIQUE : Impossible de lire le fichier pickle : {e}")
