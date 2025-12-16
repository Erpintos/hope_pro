#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_features_v7_mini.py
------------------------
Mini-test de compute_features_v7 sobre unas pocas filas de
shock_windows_new_global.csv usando SOLO las bases que sabemos
que tienes descargadas.

Comprueba:
  - Rutas a PhysioNet (interno + externo)
  - Carga de señal con wfdb
  - compute_features_v7 sin NaNs ni errores
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

# ---------------------------------------------------------
# RUTAS DEL PROYECTO
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent  # .../hope_pro

# raíz externa (disco Crucial)
PHYSIO_EXT = ROOT / "data" / "physionet"

# raíz interna (Mac)
PHYSIO_INT = Path("/Users/santiagopintospeleteiro/ecg_bases/physionet.org/files")

# Bases que SABEMOS que están descargadas en alguna de las dos rutas
ALLOWED_DBS = {
    "afdb",
    "ltafdb",
    "ptbdb",
    "ptb-xl",
    "sddb",
}

DB_ALIASES = {
    "ptbxl": "ptb-xl",
    "ptb_xl": "ptb-xl",
}

# Añadir ROOT al sys.path para importar dea_core
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.extractor_features_v7 import compute_features_v7, FEATURE_NAMES_V7


# ---------------------------------------------------------
# Helpers de ruta y carga
# ---------------------------------------------------------

def find_record_path(db: str, record: str) -> Path | None:
    """
    Intenta localizar el .hea de un registro probando:
      - disco externo: hope_pro/data/physionet/<db>/[vers]/record
      - disco interno: ecg_bases/physionet.org/files/<db>/[vers]/record
    """
    db = db.lower()
    db = DB_ALIASES.get(db, db)

    candidates: list[Path] = []

    base_ext = PHYSIO_EXT / db
    base_int = PHYSIO_INT / db

    for base in (base_ext, base_int):
        # sin subcarpeta de versión
        candidates.append(base / record)
        # con versiones típicas
        for ver in ("1.0.0", "1.0.1", "1.0.3"):
            candidates.append(base / ver / record)

    for cand in candidates:
        hea = cand.with_suffix(".hea")
        if hea.exists():
            return cand

    return None


def load_signal(db, record, start_sec, end_sec):
    """
    Carga un segmento [start_sec, end_sec) de un registro.
    Devuelve: (signal, fs)
    """
    path = find_record_path(db, record)
    if path is None:
        raise FileNotFoundError(
            f"No encuentro {db}/{record} en {PHYSIO_EXT} ni en {PHYSIO_INT}"
        )

    sig, meta = wfdb.rdsamp(str(path), channels=[0])
    fs = float(meta["fs"])
    sig = sig[:, 0].astype(np.float32)

    i1 = int(start_sec * fs)
    i2 = int(end_sec * fs)

    if i2 <= i1 or i1 < 0 or i2 > len(sig):
        raise ValueError(
            f"Índices fuera de rango para {db}/{record}: {i1}:{i2} de {len(sig)}"
        )

    return sig[i1:i2], fs


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="shock_windows_new_global.csv",
        help="Ruta al CSV (por defecto: shock_windows_new_global.csv en ROOT o ROOT/train)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=100,
        help="Número máximo de ventanas a probar (por defecto 100)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        # probar primero en ROOT/train, luego en ROOT
        p1 = ROOT / "train" / csv_path.name
        p2 = ROOT / csv_path.name
        if p1.exists():
            csv_path = p1
        else:
            csv_path = p2

    print(f"📂 Leyendo CSV: {csv_path}")

    df = pd.read_csv(csv_path)

    if "db" not in df.columns or "record" not in df.columns:
        raise ValueError(
            f"CSV sin columnas 'db' y/o 'record'. Columnas: {list(df.columns)}"
        )

    # Resolver nombres de columnas de tiempo
    start_col = None
    end_col = None
    for c in ["start_sec", "start"]:
        if c in df.columns:
            start_col = c
            break
    for c in ["end_sec", "end"]:
        if c in df.columns:
            end_col = c
            break
    if start_col is None or end_col is None:
        raise ValueError(
            f"No encuentro columnas de tiempo tipo start_sec/end_sec o start/end en {csv_path}"
        )

    # Filtrar a bases que sabemos que están descargadas
    df["db_norm"] = df["db"].astype(str).str.lower()
    mask_allowed = df["db_norm"].isin(ALLOWED_DBS)
    df_allowed = df[mask_allowed].copy()

    if df_allowed.empty:
        print(f"⚠️ No hay filas con db en {sorted(ALLOWED_DBS)}")
        return

    n = min(args.n, len(df_allowed))
    sample = df_allowed.sample(n=n, random_state=123, replace=False)

    tried = 0
    ok = 0
    missing = 0
    feat_err = 0

    for _, row in sample.iterrows():
        tried += 1
        db = str(row["db"])
        record = str(row["record"])
        start_sec = float(row[start_col])
        end_sec = float(row[end_col])

        try:
            sig, fs = load_signal(db, record, start_sec, end_sec)
        except FileNotFoundError:
            missing += 1
            continue
        except Exception:
            missing += 1
            continue

        try:
            feats, _debug = compute_features_v7(sig, fs)
            if feats is None:
                feat_err += 1
                continue
            if len(feats) != len(FEATURE_NAMES_V7):
                feat_err += 1
                continue
            if not np.all(np.isfinite(feats)):
                feat_err += 1
                continue
        except Exception:
            feat_err += 1
            continue

        ok += 1

    print("\nRESUMEN MINI-TEST V7")
    print(f"   Ventanas probadas (intento): {tried}")
    print(f"   Señales cargadas OK       : {ok}")
    print(f"   Fallos de carga (missing) : {missing}")
    print(f"   Fallos de features        : {feat_err}")

    if ok == 0:
        print("⚠️ No se ha podido obtener ninguna ventana válida. Revisa rutas/DBs.")
    else:
        print("✅ compute_features_v7 parece funcionar en al menos algunas ventanas.")


if __name__ == "__main__":
    main()