#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SCAN THRESHOLDS V6
------------------
Busca el punto de operación óptimo para el Random Forest V6.
Objetivo: reducir FN (shocks perdidos) manteniendo FP bajo control.
"""

import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="shock_windows_v6_global_FINAL.csv",
        help="CSV con las ventanas y features V6"
    )
    parser.add_argument(
        "--model",
        default="train/models/pintos_shock_v6_multibase_rf.joblib",
        help="Modelo RandomForest V6 entrenado"
    )
    args = parser.parse_args()

    print("🚀 ESCANEO DE UMBRALES V6")
    print(f"📂 CSV:    {args.csv}")
    print(f"🧠 Modelo: {args.model}")

    # 1) Cargar datos
    df = pd.read_csv(args.csv).dropna()
    print(f"🔢 Filas totales tras dropna: {len(df)}")

    FEATURES_V6 = [
        "acf_max", "acf_decay", "sdnn", "rmssd", "sampen", "lzc",
        "spec_energy_fv", "spec_bw", "amsa", "spec_ent", "org_idx",
        "slope_mean", "amp_std", "acc_rms", "phase_area", "flow_proxy",
        "energy", "zcr"
    ]

    X = df[FEATURES_V6].values
    y_true = df["shock"].values

    # 2) Cargar modelo (acepta dict o modelo directo)
    loaded = joblib.load(args.model)
    model = loaded["model"] if isinstance(loaded, dict) else loaded

    print("🧮 Calculando probabilidades (puede tardar unos minutos)...")
    y_probs = model.predict_proba(X)[:, 1]

    print("\n📊 ESCANEO DE THRESHOLDS")
    print("-" * 90)
    print(f"{'Thr':<6} | {'Sens (Recall)':<15} | {'Spec':<10} | {'FN':<8} | {'FP':<8}")
    print("-" * 90)

    for th in np.arange(0.20, 0.61, 0.05):
        y_pred = (y_probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        mark = ""
        # Marcamos candidatos “buenos”
        if sens >= 0.999 and spec >= 0.99:
            mark = "  ⭐"

        print(f"{th:.2f}   | {sens:>7.4%}       | {spec:>7.4%} | {fn:<8} | {fp:<8}{mark}")

    print("-" * 90)
    print("💡 Busca un threshold donde:")
    print("   - Sens (Recall) >= 99.9% (FN muy pocos)")
    print("   - Spec siga razonable (FP no se van a miles y miles)")
    print("   Ese threshold será tu p_th_V6 para el Engine.")

if __name__ == "__main__":
    main()