import argparse
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


def find_best_threshold(y_true, y_pred_proba):
    best_thr = 0.5
    best_f1 = 0.0

    for thr in np.linspace(0.1, 0.99, 40):
        y_pred = (y_pred_proba >= thr).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()

        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return best_thr, best_f1


def main():
    parser = argparse.ArgumentParser(description="Entrena Pintos y guarda métricas en .txt")
    parser.add_argument("--csv", type=str, required=True, help="CSV del estadio (dataset)")
    parser.add_argument("--model", type=str, required=True, help="Ruta donde guardar el modelo")
    parser.add_argument("--name", type=str, required=True, help="Nombre del estadio (MITBIH, NSRDB...)")

    args = parser.parse_args()

    csv_path = Path(args.csv)
    model_path = Path(args.model)
    log_path = Path(f"metrics_{args.name}.txt")

    print(f"📂 Cargando dataset {csv_path} ...")
    df = pd.read_csv(csv_path)

    # Features
    drop_cols = ["y", "record", "db"] if "db" in df.columns else ["y", "record"]
    X = df.drop(columns=drop_cols)
    y = df["y"]

    print(f"🧠 Entrenando modelo en {args.name} ...")

    model = RandomForestClassifier(
        n_estimators=300,
        n_jobs=-1,
        class_weight="balanced"
    )
    model.fit(X, y)

    y_pred_proba = model.predict_proba(X)[:, 1]
    thr, best_f1 = find_best_threshold(y, y_pred_proba)
    y_pred = (y_pred_proba >= thr).astype(int)

    report = classification_report(y, y_pred)

    joblib.dump(model, model_path)
    print(f"💾 Modelo guardado en {model_path}")

    # Guardar métricas
    with open(log_path, "w") as f:
        f.write(f"=== MÉTRICAS {args.name} ===\n")
        f.write(f"Threshold óptimo: {thr:.4f}\n")
        f.write(f"F1 óptimo: {best_f1:.4f}\n\n")
        f.write(report)

    print(f"📄 Métricas guardadas en {log_path}")


if __name__ == "__main__":
    main()