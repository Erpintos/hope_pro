#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug Engine V6 sobre un episodio real (RF V6 + Engine V5).

- Carga el CSV global de ventanas V6
- Filtra un registro (db, record) y un rango de tiempo
- Saca las probabilidades del Random Forest V6
- Alimenta el Engine V5 (V6 Master) ventana a ventana
- Guarda un CSV de debug con ratio, deuda, decisión, etc.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import joblib

# ------- PATHS / IMPORTS -------

ROOT_DIR = Path(__file__).resolve().parent.parent  # .../hope_pro
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dea_core.engine_v5 import PintosDEAEngineV5, EngineParams


FEATURES_V6 = [
    "acf_max", "acf_decay", "sdnn", "rmssd", "sampen", "lzc",
    "spec_energy_fv", "spec_bw", "amsa", "spec_ent", "org_idx",
    "slope_mean", "amp_std", "acc_rms", "phase_area", "flow_proxy",
    "energy", "zcr",
]


def load_model(model_path: Path):
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict):
        model = bundle["model"]
        features = bundle.get("features", FEATURES_V6)
        scaler = bundle.get("scaler", None)
    else:
        model = bundle
        features = FEATURES_V6
        scaler = None
    return model, features, scaler


def main():
    parser = argparse.ArgumentParser(description="Debug Engine V6 sobre un episodio real.")
    parser.add_argument("--csv", default="shock_windows_v6_global_FINAL.csv")
    parser.add_argument("--model", default="train/models/pintos_shock_v6_multibase_rf.joblib")
    parser.add_argument("--db", default="SDDB")
    parser.add_argument("--record", default="1.0.0/52")
    parser.add_argument("--tmin", type=float, default=27020.0,
                        help="segundo inicial (start_sec) para recorte")
    parser.add_argument("--tmax", type=float, default=27080.0,
                        help="segundo final (end_sec) para recorte")
    parser.add_argument("--out", default="debug_engine_v6_SDDB_52.csv")
    args = parser.parse_args()

    csv_path = ROOT_DIR / args.csv
    model_path = ROOT_DIR / args.model

    print("📂 CSV:", csv_path)
    print("🧠 Modelo:", model_path)
    print(f"🎯 Episodio: db={args.db}, record={args.record}, ventana [{args.tmin}, {args.tmax}]")

    if not csv_path.exists():
        raise FileNotFoundError(f"No encuentro el CSV: {csv_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"No encuentro el modelo: {model_path}")

    # 1) Cargar datos
    df = pd.read_csv(csv_path)
    mask = (
        (df["db"] == args.db)
        & (df["record"] == args.record)
        & (df["start_sec"] >= args.tmin)
        & (df["end_sec"] <= args.tmax)
    )
    sub = df[mask].copy().sort_values("start_sec")

    if sub.empty:
        raise RuntimeError("No hay filas para ese (db, record, rango de tiempo). Ajusta tmin/tmax.")

    print(f"🔢 Filas en este episodio: {len(sub)}")

    # 2) Cargar modelo RF V6
    model, feat_cols, scaler = load_model(model_path)

    # 3) Preparar X e y
    X = sub[feat_cols].to_numpy()
    y_true = sub["shock"].to_numpy()

    if scaler is not None:
        X = scaler.transform(X)

    # 4) Probabilidades del RF
    print("🧮 Calculando probabilidades RF V6...")
    y_probs = model.predict_proba(X)[:, 1]

    # 5) Engine V5 (V6 Master params por defecto)
    engine = PintosDEAEngineV5()  # usa EngineParams() por defecto (V6 Master)

    rows_out = []

    for i, (idx, row) in enumerate(sub.iterrows()):
        p = float(y_probs[i])
        t = float((row["start_sec"] + row["end_sec"]) / 2.0)

        out = engine.step(t=t, p=p, cpr=0)

        rows_out.append({
            "i": i,
            "t": t,
            "p": p,
            "shock_true": int(row["shock"]),
            "dec": out["dec"],
            "fsm": out["fsm"],
            "ratio_window": out["ratio_win"],
            "ratio": out["ratio"],
            "debt": out["debt"],
        })

    out_df = pd.DataFrame(rows_out)
    out_path = ROOT_DIR / args.out
    out_df.to_csv(out_path, index=False)

    print("💾 Debug guardado en:", out_path)
    print("👀 Primeras filas:")
    print(out_df.head(15))


if __name__ == "__main__":
    main()