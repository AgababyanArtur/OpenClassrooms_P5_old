import pickle
from pathlib import Path

# Définition des chemins
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "model" / "modele_churn_final.pkl"

print(f"Chargement du modèle depuis : {MODEL_PATH}")

ml_model = None
churn_threshold = 0.5  # Valeur par défaut de sécurité

if not MODEL_PATH.exists():
    print(f"❌ ERREUR : Le fichier {MODEL_PATH} est introuvable.")
else:
    try:
        # 1. On charge le "package" complet (le dictionnaire)
        model_package = pickle.load(MODEL_PATH)
        
        # 2. On extrait le modèle et le seuil
        # Vérifie si c'est bien le dictionnaire attendu
        if isinstance(model_package, dict) and 'model' in model_package:
            ml_model = model_package['model']
            churn_threshold = model_package.get('threshold', 0.5)
            print(f"✅ Modèle chargé. Seuil personnalisé détecté : {churn_threshold}")
        else:
            # Cas de secours si jamais on charge un modèle brut sans dictionnaire
            ml_model = model_package
            print("⚠️ Attention : Modèle chargé sans dictionnaire de métadonnées.")

    except Exception as e:
        print(f"❌ ERREUR : Impossible de charger le modèle : {e}")
        ml_model = None
