import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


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


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa PINTOS vs Neurokit por registro en MITBIH"
    )
    parser.add_argument("--csv", type=str, required=True,
                        help="CSV de MITBIH (pintos_mitbih_from_7pro.csv)")
    parser.add_argument("--model", type=str, required=True,
                        help="Modelo PINTOS (pintos_mitbih_rf_from_7pro.joblib)")
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    model_path = Path(args.model).resolve()

    print(f"📂 Cargando dataset desde {csv_path} ...")
    df = pd.read_csv(csv_path)

    if "y" not in df.columns:
        raise RuntimeError("El CSV no tiene columna 'y'.")

    if "neurokit" not in df.columns:
        raise RuntimeError("El CSV no tiene columna 'neurokit'.")

    y = df["y"].values

    # --- Preparar features igual que en train_and_log.py ---
    if "db" in df.columns:
        drop_cols = ["y", "record", "db"]
    else:
        drop_cols = ["y", "record"]

    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].values

    print(f"🧠 Cargando modelo PINTOS desde {model_path} ...")
    model = joblib.load(model_path)

    # Probabilidades globales de PINTOS en todo MITBIH
    y_pred_proba = model.predict_proba(X)[:, 1]

    # Threshold global para MITBIH (el mismo para todas las canchas)
    thr, best_f1 = find_best_threshold(y, y_pred_proba)
    print(f"\n⚙️ Threshold global PINTOS en MITBIH: {thr:.4f} (F1 global: {best_f1:.4f})\n")

    # Lista de registros (canchas)
    records = sorted(df["record"].unique())
    results = []

    for rec in records:
        mask = (df["record"] == rec)
        y_rec = y[mask]

        # PINTOS en este registro
        y_proba_rec = y_pred_proba[mask]
        y_pintos = (y_proba_rec >= thr).astype(int)
        prec_p, rec_p, f1_p, tp_p, fp_p, fn_p = compute_stats(y_rec, y_pintos)

        # Neurokit en este registro
        y_neuro = df.loc[mask, "neurokit"].values.astype(int)
        prec_n, rec_n, f1_n, tp_n, fp_n, fn_n = compute_stats(y_rec, y_neuro)

        results.append({
            "record": rec,
            "player": "PINTOS",
            "precision": prec_p,
            "recall": rec_p,
            "f1": f1_p,
            "tp": tp_p,
            "fp": fp_p,
            "fn": fn_p,
            "support": len(y_rec)
        })

        results.append({
            "record": rec,
            "player": "neurokit",
            "precision": prec_n,
            "recall": rec_n,
            "f1": f1_n,
            "tp": tp_n,
            "fp": fp_n,
            "fn": fn_n,
            "support": len(y_rec)
        })

    res_df = pd.DataFrame(results)

    # Tabla larga (dos filas por cancha)
    print("=== PINTOS vs Neurokit por registro (MITBIH) ===")
    print(res_df.sort_values(["record", "player"]).to_string(
        index=False,
        float_format=lambda x: f"{x:0.4f}"
    ))

    # Resumen compacto: una fila por registro con F1 de ambos
    summary = res_df.pivot(index="record", columns="player", values="f1")
    print("\n=== Resumen F1 por registro ===")
    print(summary.to_string(float_format=lambda x: f"{x:0.4f}"))


if __name__ == "__main__":
    main()