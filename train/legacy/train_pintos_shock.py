import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report, confusion_matrix


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "shock_windows_mitbih.csv"
MODEL_PATH = ROOT / "pintos_shock_rf.joblib"


def main():
    print(f"📂 Cargando ventanas shock desde {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    print("Nº ventanas:", len(df))

    # Columnas de features
    feature_cols = ["duration", "energy", "vf_ratio",
     "vt_ratio", "low_ratio", "hf_ratio"]


    X = df[feature_cols].to_numpy(dtype=float)
    y = df["shock"].astype(int).to_numpy()

    print("Nº features:", X.shape[1])

    # Entrenamiento RF
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
    )
    clf.fit(X, y)

    # Buscar umbral óptimo por F1
    proba = clf.predict_proba(X)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 19)

    best_f1 = -1.0
    best_thr = 0.5
    for thr in thresholds:
        preds = (proba >= thr).astype(int)
        f1 = f1_score(y, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    clf.threshold_ = float(best_thr)

    # Métricas
    y_pred = (proba >= best_thr).astype(int)
    auc = roc_auc_score(y, proba)
    f1 = f1_score(y, y_pred)
    print("\n=== PINTOS-SHOCK TRAINING REPORT (AGC+spectral features) ===")
    print(f"AUC: {auc:.6f}")
    print(f"Threshold óptimo: {best_thr:.4f}")
    print(f"F1 óptimo: {f1:.6f}\n")

    print(classification_report(y, y_pred, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y, y_pred))

    # Guardar modelo
    import joblib
    joblib.dump(clf, MODEL_PATH)
    print(f"\n💾 Modelo shock guardado en {MODEL_PATH}")


if __name__ == "__main__":
    main()