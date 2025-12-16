#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DEBUG ENGINE V6 - BATCH
-----------------------

Simula el Engine V5/V6 sobre episodios definidos en un CSV de ventanas
con features V6 ya calculadas.

- CSV de entrada: ventanas con columnas:
    db, record, start_sec, end_sec, shock, acf_max, acf_decay, ...

- Para cada (db, record) presente en el CSV:
    * Ordena por start_sec
    * Calcula p = RF_V6(db, features)
    * Alimenta PintosDEAEngineV5 ventana a ventana
    * Guarda un CSV de debug con:
        i, t, p, shock_label, ratio, debt, decision, fsm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ---------------------------
# IMPORT PATH FIX
# ---------------------------

ROOT = Path(__file__).resolve().parent.parent  # .../hope_pro
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.engine_v5.engine_v5 import PintosDEAEngineV5, EngineParams


# ---------------------------
# CONFIG
# ---------------------------

# Features V6 (las mismas que usamos en el entrenamiento)
FEATURES_V6 = [
    "acf_max", "acf_decay", "sdnn", "rmssd", "sampen", "lzc",
    "spec_energy_fv", "spec_bw", "amsa", "spec_ent", "org_idx",
    "slope_mean", "amp_std", "acc_rms", "phase_area", "flow_proxy",
    "energy", "zcr",
]


def load_rf_model(model_path: Path):
    """Carga el modelo RF V6, soportando dict o RF directo."""
    model_obj = joblib.load(model_path)

    # Si es un dict, buscamos dentro el objeto que tenga predict_proba
    if isinstance(model_obj, dict):
        rf = None
        for k, v in model_obj.items():
            if hasattr(v, "predict_proba"):
                rf = v
                print(f"🧠 Modelo cargado como dict → usando clave '{k}'.")
                break

        if rf is None:
            raise RuntimeError(
                f"❌ El dict del modelo no tiene ningún objeto con 'predict_proba'. "
                f"Claves disponibles: {list(model_obj.keys())}"
            )
        return rf

    # Si no es dict, asumimos que es el RF directamente
    print("🧠 Modelo cargado como RandomForest directo.")
    return model_obj


def run_episode(df_all: pd.DataFrame, rf_model, db: str, record, out_dir: Path):
    """Ejecuta el engine sobre todas las ventanas de un (db, record)."""
    # Nos aseguramos de tratar siempre record como texto
    record_str = str(record)

    print(f"\n🔍 Episodio: {db}/{record_str}")

    # Filtrado robusto: convertimos la columna a string para evitar líos con ints
    df = df_all[
        (df_all["db"] == db)
        & (df_all["record"].astype(str) == record_str)
    ].copy()

    df = df.sort_values("start_sec").reset_index(drop=True)

    if df.empty:
        print("  ⚠️ Sin filas para este episodio. Saltando.")
        return

    print(f"  🔢 Ventanas encontradas: {len(df)}")

    # Extraemos features y etiquetas
    X = df[FEATURES_V6].to_numpy()
    y_true = df["shock"].to_numpy()

    # Probabilidades RF (clase 1 = shock)
    y_prob = rf_model.predict_proba(X)[:, 1]

    # Engine con los parámetros V6
    params = EngineParams()
    engine = PintosDEAEngineV5(params=params)

    rows_debug = []
    shock_time = None

    for i, (row, p) in enumerate(zip(df.itertuples(), y_prob)):
        t_center = 0.5 * (row.start_sec + row.end_sec)
        out = engine.step(t_center, float(p), cpr=0)

        rows_debug.append({
            "i": i,
            "t": t_center,
            "p": float(p),
            "shock_label": int(row.shock),
            "ratio": out["ratio"],
            "debt": out["debt"],
            "decision": out["dec"],
            "fsm": out["fsm"],
        })

        if out["dec"] == "SHOCK_ADVISED" and shock_time is None:
            shock_time = t_center

    df_debug = pd.DataFrame(rows_debug)

    # Nombre de archivo: debug_engine_v6_<DB>_<RECORD>.csv
    rec_sanit = record_str.replace("/", "_")
    out_path = out_dir / f"debug_engine_v6_{db}_{rec_sanit}.csv"
    df_debug.to_csv(out_path, index=False)

    print(f"  💾 Debug guardado en: {out_path}")
    if shock_time is not None:
        print(f"  ⚡ SHOCK_ADVISED a t = {shock_time:.2f}s")
    else:
        print("  ❌ No se llegó a SHOCK_ADVISED en este episodio.")

def main():
    parser = argparse.ArgumentParser(
        description="Debug batch del Engine V6 sobre episodios en CSV."
    )
    parser.add_argument(
        "--csv",
        default="shock_windows_v6_HARD_CASES.csv",
        help="CSV de ventanas con features V6 (por defecto shock_windows_v6_HARD_CASES.csv)",
    )
    parser.add_argument(
        "--model",
        default="train/models/pintos_shock_v6_multibase_rf.joblib",
        help="Ruta al modelo RF V6 entrenado (joblib).",
    )
    parser.add_argument(
        "--out",
        default="debug_hard_cases",
        help="Carpeta de salida para los CSV de debug.",
    )

    args = parser.parse_args()

    csv_path = Path(args.csv)
    model_path = Path(args.model)
    out_dir = Path(args.out)

    print(f"📂 CSV:    {csv_path.resolve()}")
    print(f"🧠 Modelo: {model_path.resolve()}")

    if not csv_path.exists():
        raise FileNotFoundError(f"No se encuentra el CSV: {csv_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"No se encuentra el modelo: {model_path}")

    df_all = pd.read_csv(csv_path)
    print(f"\n📊 Total filas en CSV: {len(df_all)}")

    out_dir.mkdir(exist_ok=True)
    print(f"📂 Carpeta de salida: {out_dir.resolve()}")

    # Cargar modelo RF (dict o directo)
    rf = load_rf_model(model_path)

    # Lista de episodios = todas las combinaciones (db, record) presentes
    episodes = sorted(df_all[["db", "record"]].drop_duplicates().itertuples(index=False))

    print("\n🎯 Episodios detectados en el CSV:")
    for ep in episodes:
        print(f"   - {ep.db}/{ep.record}")

    # Ejecutar debug por cada episodio
    for ep in episodes:
        run_episode(df_all, rf, ep.db, ep.record, out_dir)


if __name__ == "__main__":
    main()