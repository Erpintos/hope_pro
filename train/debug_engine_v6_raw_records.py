#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug del Engine V6 directamente sobre registros WFDB (sin depender del CSV global).

Prueba, por ejemplo:
- MITBIH 200, 203
- VFDB 421, 425

Pipeline:
  WFDB -> compute_features_v6 -> scaler RF V6 -> Engine V5 -> CSV de debug
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
import joblib

# -----------------------------------------------------------
# 1) RUTAS BÁSICAS
# -----------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent   # .../hope_pro
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.extractor_features_v6 import compute_features_v6
from dea_core.engine_v5.engine_v5 import PintosDEAEngineV5, EngineParams

# Carpeta donde están las bases PhysioNet
DB_ROOT = Path("/Users/santiagopintospeleteiro/Documents/Proyecto/hope_pro/data/physionet")

DB_MAP = {
    "MITBIH": "mitdb",
    "VFDB":   "vfdb",
    "AFDB":   "afdb",
    "LTAFDB": "ltafdb",
    "SDDB":   "sddb",
    "PTBDB":  "ptbdb",
}

MODEL_PATH = Path("train/models/pintos_shock_v6_multibase_rf.joblib")


# -----------------------------------------------------------------
# 2) EPISODIOS A PROBAR (AQUÍ ESTÁN TUS 200, 203, 421, 425)
#    Ajusta t_start / t_end si quieres centrar en segmentos concretos
# -----------------------------------------------------------------
EPISODES = [
    # MIT-BIH Arrhythmia
    {
        "name": "MITBIH_200_full",
        "db": "MITBIH",
        "record": "200",
        "t_start": 0.0,
        "t_end": None,   # None = hasta el final del registro
    },
    {
        "name": "MITBIH_203_full",
        "db": "MITBIH",
        "record": "203",
        "t_start": 0.0,
        "t_end": None,
    },

    # VFDB
    {
        "name": "VFDB_421_full",
        "db": "VFDB",
        "record": "421",
        "t_start": 0.0,
        "t_end": None,
    },
    {
        "name": "VFDB_425_full",
        "db": "VFDB",
        "record": "425",
        "t_start": 0.0,
        "t_end": None,
    },
]


# -----------------------------------------------------------
# 3) FUNCIONES AUXILIARES
# -----------------------------------------------------------

def load_record_signal(db: str, record: str):
    """
    Carga una señal WFDB de la base correspondiente.
    Devuelve: x (1D), fs
    """
    db_key = db.strip().upper()
    folder = DB_MAP.get(db_key)
    if folder is None:
        raise ValueError(f"DB desconocida: {db}")

    rec_path = DB_ROOT / folder / record

    # Probar sin extensión
    sig, fields = wfdb.rdsamp(str(rec_path))
    fs = float(fields["fs"])
    x = sig[:, 0].astype(float)   # canal 0

    return x, fs


def make_windows(x: np.ndarray, fs: float, t_start: float, t_end: float | None,
                 win_sec: float = 8.0, hop_sec: float = 2.0):
    """
    Genera ventanas [t0, t1] y segmentos de señal para el episodio.
    """
    n = len(x)
    total_sec = n / fs

    if t_end is None or t_end > total_sec:
        t_end = total_sec

    win_samples = int(win_sec * fs)
    hop_samples = int(hop_sec * fs)

    segments = []
    meta = []

    start_t = t_start
    start_idx = int(start_t * fs)
    end_total_idx = int(t_end * fs)

    idx = start_idx
    while idx + win_samples <= end_total_idx:
        seg = x[idx: idx + win_samples]
        t0 = idx / fs
        t1 = (idx + win_samples) / fs
        segments.append(seg)
        meta.append((t0, t1))
        idx += hop_samples

    return segments, meta


def run_episode_raw(rf, ep, out_dir):
    name = ep["name"]
    db = ep["db"]
    record = ep["record"]
    t_start = ep["t_start"]
    t_end = ep["t_end"]

    print(f"\n🔍 Episodio RAW: {name}  ({db}/{record})  [{t_start}, {t_end}]")

    # Aquí ya tienes tu lógica de lectura con wfdb, etc.
    # Asumo que ya tienes algo como:
    #   - cargar señal cruda con wfdb
    #   - trocear en ventanas
    #   - construir X_windows, t_centers, y_true, etc.

    # ... deja TODO igual salvo la parte del modelo ...

    # Cuando tengas X_windows (shape: [N, 18]) haces:
    y_prob = rf.predict_proba(X_windows)[:, 1]

    params = EngineParams()
    engine = PintosDEAEngineV5(params=params)

    rows = []
    shock_time = None

    for i, (t_c, p, y) in enumerate(zip(t_centers, y_prob, y_true)):
        out = engine.step(float(t_c), float(p), cpr=0)

        rows.append({
            "i": i,
            "t": float(t_c),
            "p": float(p),
            "shock_label": int(y),
            "ratio": out["ratio"],
            "debt": out["debt"],
            "decision": out["dec"],
            "fsm": out["fsm"],
        })

        if out["dec"] == "SHOCK_ADVISED" and shock_time is None:
            shock_time = float(t_c)

    df_debug = pd.DataFrame(rows)

    rec_sanit = record.replace("/", "_")
    out_path = out_dir / f"debug_engine_v6_RAW_{db}_{rec_sanit}_{name}.csv"
    df_debug.to_csv(out_path, index=False)

    print(f"   💾 Debug guardado en: {out_path}")
    if shock_time is not None:
        print(f"   ⚡ SHOCK_ADVISED a t = {shock_time:.2f}s")
    else:
        print("   ❌ No se llegó a SHOCK_ADVISED en este tramo.")

def main():
    print(f"📂 CSV/RAW se leen desde PhysioNet (no desde el CSV global)")
    print(f"🧠 Modelo: {MODEL_PATH.resolve()}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No se encuentra el modelo: {MODEL_PATH}")

    # Cargamos el modelo y lo normalizamos a un solo objeto RF
    model_obj = joblib.load(MODEL_PATH)
    if isinstance(model_obj, dict):
        rf = model_obj["rf"]
    else:
        rf = model_obj

    out_dir = Path("debug_raw_v6")
    out_dir.mkdir(exist_ok=True)

    print(f"📂 Carpeta de salida: {out_dir.resolve()}")

    for ep in RAW_EPISODES:
        run_episode_raw(rf, ep, out_dir)