from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

# Paths
ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "models" / "heart_lr_pipeline.joblib"

# Carga única (cuando se importa el módulo)
_bundle = joblib.load(BUNDLE_PATH)
_model = _bundle["model"]
_t = float(_bundle["threshold"])
_feature_names = list(_bundle.get("feature_names", []))


def predict_one(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    payload: dict con las columnas crudas (como en el CSV, sin preprocesar).
    return: dict con probabilidad y clase usando umbral _t.
    """
    # 1) armar DataFrame de 1 fila
    X_raw = pd.DataFrame([payload])

    # 2) validación mínima de columnas
    if _feature_names:
        missing = [c for c in _feature_names if c not in X_raw.columns]
        if missing:
            raise ValueError(f"Faltan columnas: {missing}")

        # reordenar columnas para consistencia
        X_raw = X_raw[_feature_names]

    # 3) inferencia
    prob = float(_model.predict_proba(X_raw)[:, 1][0])
    pred = int(prob >= _t)

    return {"prob": prob, "pred": pred, "threshold": _t}


if __name__ == "__main__":
    sample = {
        "Age": int(input("Age: ")),
        "Sex": input("Sex (M/F): "),
        "ChestPainType": input("ChestPainType (TA/ATA/NAP/ASY): "),
        "RestingBP": int(input("RestingBP: ")),
        "Cholesterol": int(input("Cholesterol: ")),
        "FastingBS": int(input("FastingBS (0/1): ")),
        "RestingECG": input("RestingECG (Normal/ST/LVH): "),
        "MaxHR": int(input("MaxHR: ")),
        "ExerciseAngina": input("ExerciseAngina (Y/N): "),
        "Oldpeak": float(input("Oldpeak: ")),
        "ST_Slope": input("ST_Slope (Up/Flat/Down): "),
    }

    print(predict_one(sample))

