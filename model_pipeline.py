import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =============================================================================
# Configuration MLflow (atelier 5)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
# Par défaut : base SQLite locale. Pour utiliser le conteneur MLflow :
#   export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{BASE_DIR / 'mlflow.db'}")
PREPROCESS_PATH = BASE_DIR / "preprocess.joblib"
NUM_COLS = ["age", "education-num", "log_capital_gain", "log_capital_loss"]
CAT_COLS = ["workclass", "marital-status", "occupation"]
MLFLOW_EXPERIMENT = "adult_prediction"


def prepare_data(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df = df.drop_duplicates()
    df = df.replace("?", np.nan)
    df = df.dropna(subset=["workclass", "occupation"]).reset_index(drop=True)

    df["vit_chez_parents"] = (df["relationship"] == "Own-child").astype(int)
    df["log_capital_gain"] = np.log1p(df["capital-gain"])
    df["log_capital_loss"] = np.log1p(df["capital-loss"])

    scaler = StandardScaler().fit(df[NUM_COLS])
    num = pd.DataFrame(scaler.transform(df[NUM_COLS]), columns=NUM_COLS)
    num["age_carre"] = num["age"] ** 2

    # Sauvegarde du scaler pour appliquer le même prétraitement à la prédiction
    joblib.dump(scaler, PREPROCESS_PATH)

    dummies = pd.get_dummies(df[CAT_COLS], drop_first=True, dtype=int)

    x = pd.concat([num, df[["vit_chez_parents"]], dummies], axis=1)
    y = pd.cut(df["hours-per-week"], [0, 34, 45, 99], labels=[0, 1, 2]).astype(int)

    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def train_model(x_train, y_train):
    model = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=700,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=5.0,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy :", round(accuracy, 4))
    return accuracy


def save_model(model, path):
    joblib.dump(model, path)
    print("Modele sauvegarde")


def load_model(path):
    model = joblib.load(path)
    print("Modele charge")
    return model


def predict(model, features):
    """Prédit la classe d'heures travaillées à partir des données brutes d'une personne.

    Applique le même prétraitement que prepare_data() : colonnes calculées,
    mise à l'échelle (scaler sauvegardé à l'entraînement) et encodage one-hot.
    """
    df = pd.DataFrame([features])
    cols = list(getattr(model, "feature_names_in_", []))

    if PREPROCESS_PATH.exists() and "age" in df.columns:
        scaler = joblib.load(PREPROCESS_PATH)
        defaults = {"education-num": 10, "capital-gain": 0, "capital-loss": 0, "relationship": ""}
        for col, val in defaults.items():
            if col not in df.columns:
                df[col] = val
        df["vit_chez_parents"] = (df["relationship"] == "Own-child").astype(int)
        df["log_capital_gain"] = np.log1p(pd.to_numeric(df["capital-gain"]))
        df["log_capital_loss"] = np.log1p(pd.to_numeric(df["capital-loss"]))
        num = pd.DataFrame(scaler.transform(df[NUM_COLS]), columns=NUM_COLS)
        num["age_carre"] = num["age"] ** 2
        dummies = pd.get_dummies(df.reindex(columns=CAT_COLS), dtype=int)
        x = pd.concat([num, df[["vit_chez_parents"]], dummies], axis=1)
    else:
        x = pd.get_dummies(df, dtype=int)

    if cols:
        x = x.reindex(columns=cols, fill_value=0)
    return model.predict(x)[0]


# =============================================================================
# Suivi MLflow (atelier 5)
# =============================================================================
def setup_mlflow():
    """Configure MLflow : base SQLite locale + nom de l'expérience."""
    import mlflow  # import local : MLflow n'est pas nécessaire dans l'image Docker

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def log_to_mlflow(model, metrics, run_name="train", model_path=None):
    """Enregistre un run MLflow : hyperparamètres, métriques, modèle et artefact."""
    import mlflow
    import mlflow.sklearn

    setup_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        # 1) Hyperparamètres
        mlflow.log_param("model_type", type(model).__name__)
        if hasattr(model, "get_params"):
            params = {
                k: v
                for k, v in model.get_params().items()
                if isinstance(v, (int, float, str, bool)) or v is None
            }
            mlflow.log_params(params)

        # 2) Métriques (evaluate_model renvoie l'accuracy)
        if isinstance(metrics, dict):
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        else:
            mlflow.log_metric("accuracy", float(metrics))

        # 3) Modèle au format MLflow
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
            ],
        )

        # 4) Artefact : le fichier model.joblib sauvegardé
        if model_path is not None and Path(model_path).exists():
            mlflow.log_artifact(str(model_path))

        return run.info.run_id
