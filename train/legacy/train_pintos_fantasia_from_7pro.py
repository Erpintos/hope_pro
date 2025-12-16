import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

ROOT = Path(__file__).resolve().parent

CSV_PATH = ROOT / "pintos_fantasia_from_7pro.csv"
MODEL_PATH = ROOT / "pintos_fantasia_rf_from_7pro.joblib"


def find_best_threshold(y_true, y_pred_proba):
    best_thr = 0.5
    best_f1 = 0.0

    for thr in np.linspace(0.1, 0.99, 40):
        y_pred = (y_pred_proba >= thr).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()

        precision = tp / (tp + fp + 1e-9)
        recall = tp / (fn + tp + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return best_thr, best_f1


def main():
    print(f"📂 Cargando dataset desde {CSV_PATH} ...")

    if not CSV_PATH.exists():
        print(f"❌ ERROR: no existe el CSV {CSV_PATH}")
        print("   Primero ejecuta build_pintos_fantasia_from_7pro.py para generarlo.")
        return

    df = pd.read_csv(CSV_PATH)

    # Puedes quitar/añadir columnas aquí si luego metemos más features
    X = df.drop(columns=["y", "record", "db"])
    y = df["y"]

    print("Nº muestras:", len(df))

    model = RandomForestClassifier(
        n_estimators=300,
        n_jobs=-1,
        class_weight="balanced"  # Fantasia puede tener mucho negativo
    )
    model.fit(X, y)

    y_pred_proba = model.predict_proba(X)[:, 1]

    thr, best_f1 = find_best_threshold(y, y_pred_proba)

    print("\n=== Resultados FANTASIA ===")
    print("Threshold óptimo:", thr)
    print("F1 óptimo:", best_f1)

    y_pred = (y_pred_proba >= thr).astype(int)
    print(classification_report(y, y_pred))

    joblib.dump(model, MODEL_PATH)
    print("Modelo guardado en", MODEL_PATH)


if __name__ == "__main__":
    main()