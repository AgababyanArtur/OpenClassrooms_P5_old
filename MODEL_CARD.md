:Documentation Modèle:MODEL_CARD.md

# 🤖 Fiche Modèle (Model Card)

## 📝 Détails du Modèle

* Nom : Churn Prediction Classifier
* Version : 1.1.0
* Date : Janvier 2026
* Type : Classification Binaire (Apprentissage Supervisé)
* Algorithme : RendomForestClassifier (Ensemble Learning)
* Auteur : Artur Agababyan
* Licence : MIT / Propriétaire

# 🎯 Objectif

L'objectif de ce modèle est de prédire si un employé est susceptible de quitter l'entreprise à court/moyen terme.
Il est utilisé par l'équipe RH pour identifier les talents à risque et proposer des actions de rétention préventives.

# 📊 Données d'Entraînement

Le modèle a été entraîné sur un jeu de données historique contenant des informations socio-professionnelles sur les employés.

* Source : Données internes RH (```final_dataset.csv```).
* Volume : 1470 entrées.
* Cible (Target) : ```a_quitte_l_entreprise``` (1 = Départ, 0 = Reste).

### Features utilisées (Variables d'entrée)

Le modèle se base sur 10 variables clés identifiées lors de la modélisation et optimisation du modèle :

1. ```ratio_surcharge_anciennete``` (Float) : Ratio charge de travail / années.
2. ```nombre_participation_pee``` (Int) : Participation au plan d'épargne.
3. ```departement_consulting``` (Float/Bool) : Appartenance au département Consulting.
4. ```age``` (Int) : Âge de l'employé.
5. ```poste_consultant``` (Float/Bool) : Poste occupé.
6. ```tension_salaire``` (Float) : Indicateur de satisfaction salariale.
7. ```statut_marital_marie``` (Float/Bool) : Situation familiale.
8. ```annees_dans_l_entreprise``` (Int) : Ancienneté.
9. ```satisfaction_globale_moyenne``` (Float) : Note de satisfaction générale.
10. ```satisfaction_employee_nature_travail``` (Int) : Note sur le travail quotidien.

# ⚙️ Traitement et Pipeline

Les données brutes subissent les transformations suivantes avant d'être injectées dans le modèle 

* **Encodage** : One-Hot Encoding pour les variables catégorielles.
* **Sélection** : Conservation uniquement des 10 features les plus influentes.

# 📈 Performances

Le modèle a été évalué sur un jeu de validation indépendant. Les métriques ci-dessous reflètent la performance réelle du modèle en production.

| Métrique | Score Obtenu | Interprétation |
| ---: | :---: | :--- |
| ROC-AUC | 0.806 | Bonne capacité globale du modèle à distinguer les profils partants des restants. |
| Recall | 76.60% | Priorité du modèle. Nous détectons plus de 3 départs réels sur 4. C'est le chiffre clé pour la rétention. |
| Precision | 31.30% | Pour capturer un maximum de départs, le modèle accepte de lever des fausses alertes (voir Limitations). |
| F1-Score | 0.44 | Moyenne harmonique, impactée par le déséquilibre de classe et le choix de favoriser le Rappel. |

Matrice de confusion sur validation :

* Vrais Positifs (Départs détectés) : 36

* Faux Négatifs (Départs ratés) : 11

# ⚠️ Limitations et Biais

Il est crucial pour les utilisateurs (RH) de comprendre les limites de cet outil d'aide à la décision :

1. **Le compromis "Mieux vaut prévenir que guérir" (Précision vs Rappel)**

    La précision est volontairement basse (31%).

    * **Concrètement** : Lorsque le modèle signale 10 employés à risque, environ 3 partiront réellement, tandis que 7 resteront probablement.

    * **Impact métier** : Cela génère des "fausses alertes". Les RH devront analyser les dossiers suggérés par l'IA. Nous considérons que le coût d'une vérification inutile est inférieur au coût de la perte d'un talent non détecté.

2. **Biais Historique**

    Le modèle apprend des départs passés. Si les raisons de départ changent (ex: nouvelle politique de télétravail, crise économique externe), les prédictions pourraient devenir moins pertinentes (Data Drift).

3. **Gestion des données manquantes**

    Le modèle actuel ne gère pas les valeurs nulles en entrée. L'API renverra une erreur explicite (422 Validation Error) si une donnée est manquante.

# 🔄 Protocole de Maintenance

Pour garantir la pérennité du service :

1. **Monitoring** :

    * Toutes les prédictions sont historisées dans la table ```prediction_logs``` (PostgreSQL).

    * Une revue trimestrielle doit comparer les prédictions (J-90) avec les départs effectifs.

2. **Réentraînement** :

    * Si le **Rappel (Recall) descend sous 70%**, un réentraînement est nécessaire avec les nouvelles données RH.

# 🛠️ Exemple d'Utilisation (API)

**Endpoint :** ```POST /predict```

**Payload JSON :**
```json
{
  "ratio_surcharge_anciennete": 0.14,
  "nombre_participation_pee": 0,
  "departement_consulting": 0.0,
  "age": 41,
  "poste_consultant": 0.0,
  "tension_salaire": 0.0003,
  "statut_marital_marie": 0.0,
  "annees_dans_l_entreprise": 2,
  "satisfaction_globale_moyenne": 2.0,
  "satisfaction_employee_nature_travail":
}
```
