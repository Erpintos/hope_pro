import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DETECTORS = ["neurokit", "hamilton", "pantom", "christov", "elgendi", "engzee", "gqrs", "wqrs"]


def compute_stats(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return precision, recall, f1, tp, fp, fn


def find_best_threshold(y_true, y_pred_proba):
    best_thr = 0.5
    best_f1 = 0.0

    for thr in np.linspace(0.1, 0.99, 40):
        y_pred = (y_pred_proba >= thr).astype(int)
        precision, recall, f1, _, _, _ = compute_stats(y_true, y_pred)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return best_thr, best_f1


def evaluate(csv_path: Path, model_path: Path, db_name: str):
    print(f"📂 Cargando dataset desde {csv_path} ...")
    df = pd.read_csv(csv_path)

    if "y" not in df.columns:
        raise RuntimeError("El CSV no tiene columna 'y' (label).")

    y = df["y"].values

    # --- Evaluar los 7 PRO individuales ---
    results = []

    for det in DETECTORS:
        if det not in df.columns:
            print(f"⚠️ Detector {det} no está en el CSV, se salta.")
            continue

        y_pred = df[det].values.astype(int)
        precision, recall, f1, tp, fp, fn = compute_stats(y, y_pred)

        results.append({
            "player": det,
            "type": "PRO",
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        })

    # --- Evaluar PINTOS (RandomForest) ---
    print(f"🧠 Cargando modelo PINTOS desde {model_path} ...")
    model = joblib.load(model_path)

            # --- Preparar features (igual que en train_and_log.py) ---
    if "db" in df.columns:
        drop_cols = ["y", "record", "db"]
    else:
        drop_cols = ["y", "record"]

    # PINTOS NO fue entrenado con 'wqrs', así que la excluimos como feature
    extra_drop = []
    if "wqrs" in df.columns:
        extra_drop = ["wqrs"]

    feature_cols = [c for c in df.columns if c not in drop_cols + extra_drop]

    X = df[feature_cols].values

    y_pred_proba = model.predict_proba(X)[:, 1]
    thr, best_f1 = find_best_threshold(y, y_pred_proba)
    y_pred_pintos = (y_pred_proba >= thr).astype(int)

    precision, recall, f1, tp, fp, fn = compute_stats(y, y_pred_pintos)

    results.append({
        "player": "PINTOS",
        "type": "META",
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "thr": thr,
    })

    # --- Mostrar resultados ordenados por F1 ---
    res_df = pd.DataFrame(results).sort_values("f1", ascending=False)

    print(f"\n=== Partido en {db_name} ===")
    print(f"Nº muestras: {len(df)}")
    print(res_df.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))

    # Info extra del threshold de Pintos
    row_pintos = res_df[res_df["player"] == "PINTOS"].iloc[0]
    print(f"\n⚙️ PINTOS en {db_name}: threshold óptimo ~ {row_pintos.get('thr', thr):0.3f}")

    return res_df


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa los 7 PRO vs PINTOS en una base concreta."
    )
    parser.add_argument("--csv", type=str, required=True,
                        help="Ruta al CSV de la base (p.ej. pintos_nsrdb_from_7pro.csv)")
    parser.add_argument("--model", type=str, required=True,
                        help="Ruta al modelo PINTOS (p.ej. pintos_nsrdb_rf_from_7pro.joblib)")
    parser.add_argument("--name", type=str, required=True,
                        help="Nombre corto de la base (MITBIH, NSRDB, FANTASIA, etc.)")

    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    model_path = Path(args.model).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"No se encuentra el CSV: {csv_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"No se encuentra el modelo: {model_path}")

    evaluate(csv_path, model_path, args.name)


if __name__ == "__main__":
    main()