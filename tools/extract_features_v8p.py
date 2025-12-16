#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_features_v8p.py
-----------------------
Genera el dataset de features V8P para entrenar el RF.

Uso típico:
  python tools/extract_features_v8p.py --db ALL --turbo

Salida:
  train/features_v8p_X.npy
  train/features_v8p_y.npy
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

import numpy as np
import wfdb

# ==========================
# RUTAS / IMPORTS DEL PROYECTO
# ==========================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ⬇️ IMPORTA TU EXTRACTOR NUEVO (que ya tienes en engine_v8)
from dea_core.engine_v8.extractor_features_v8p import (
    compute_features_v8p,
    FEATURE_NAMES_V8P,
)

# Directorios donde buscar Physionet
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

OUT_DIR = ROOT / "train"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================
# CONFIG EPISODIOS
# ==========================
# 1 = SHOCK, 0 = NO_SHOCK

EPISODES = {
    "vfdb": {
        "418": 1,
        "419": 1,
        "420": 1,
        "421": 1,
        "422": 1,
        "424": 1,
        "426": 1,
    },
    "mitdb": {
        "207": 1,   # shock

        # no shock + hard negatives
        "100": 0,
        "101": 0,
        "103": 0,
        "106": 0,
        "113": 0,
        "115": 0,
        "117": 0,
        "118": 0,
        "119": 0,
        "123": 0,
        "200": 0,
        "202": 0,
        "203": 0,
        "208": 0,
        "221": 0,
        "233": 0,
    },
    # Más bases se podrán añadir aquí (sddb, nsrdb, etc.)
}


# ==========================
# UTILIDADES
# ==========================

def load_record(db: str, rec: str):
    """
    Carga db/rec desde alguno de los PHYSIONET_DIRS.
    Devuelve (signal, fs).
    """
    for base in PHYSIONET_DIRS:
        candidates = [base / db / rec, base / db / "1.0.0" / rec]
        for p in candidates:
            hea = p.with_suffix(".hea")
            if hea.exists():
                sig, meta = wfdb.rdsamp(str(p), channels=[0])
                fs = float(meta["fs"])
                return sig[:, 0].astype(np.float32), fs

    raise FileNotFoundError(f"No encuentro {db}/{rec} en {PHYSIONET_DIRS}")


def build_dataset(selected_dbs: list[str], turbo: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Recorre EPISODES y genera:
      X: matriz [n_ventanas, n_features]
      y: vector [n_ventanas]
    Ventanas 8 s, step 2 s.
    """
    X_list = []
    y_list = []

    for db in selected_dbs:
        if db not in EPISODES:
            print(f"⚠️  DB {db} sin EPISODIOS definidos, se ignora.")
            continue

        for rec, label in EPISODES[db].items():
            print(f"🔎 {db}/{rec} (label={label})...")
            try:
                sig, fs = load_record(db, rec)
            except Exception as e:
                print(f"   ❌ Error cargando {db}/{rec}: {e}")
                continue

            fs = float(fs)
            win_len = 8.0
            step = 2.0
            win_samples = int(win_len * fs)
            step_samples = int(step * fs)

            n = len(sig)
            if n < win_samples:
                print(f"   ⚠️ Demasiado corto ({n} muestras), se salta.")
                continue

            # Recorrido ventana deslizante
            n_windows = 0
            for i in range(0, n - win_samples + 1, step_samples):
                win = sig[i : i + win_samples]

                try:
                    feats, _ = compute_features_v8p(win, fs)
                    feats = np.asarray(feats, dtype=np.float32).flatten()
                    if feats.shape[0] != len(FEATURE_NAMES_V8P):
                        print(f"   ⚠️ Dim features inesperada {feats.shape}, se salta ventana.")
                        continue
                    if not np.all(np.isfinite(feats)):
                        print("   ⚠️ NaNs/inf en features, se salta ventana.")
                        continue
                except Exception as e:
                    print(f"   ⚠️ Error extracción features en ventana {i}: {e}")
                    continue

                X_list.append(feats)
                y_list.append(label)
                n_windows += 1

            print(f"   ✅ Ventanas válidas: {n_windows}")

    if not X_list:
        raise RuntimeError("No se generó ninguna ventana válida. Revisa rutas/bases.")

    X = np.vstack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)

    print(f"\n📦 Dataset V8P generado: X.shape={X.shape}, y.shape={y.shape}")
    return X, y


# ==========================
# MAIN
# ==========================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--db",
        type=str,
        default="ALL",
        help="Base a usar: ALL, vfdb, mitdb (por ahora).",
    )
    ap.add_argument(
        "--turbo",
        action="store_true",
        help="Flag placeholder (por si luego queremos paralelizar).",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    if args.db.upper() == "ALL":
        selected_dbs = list(EPISODES.keys())
    else:
        selected_dbs = [args.db.lower()]

    print(f"🏁 Extractor V8P — DBs: {selected_dbs}  TURBO={args.turbo}")
    print(f"📂 Guardando en: {OUT_DIR}")

    X, y = build_dataset(selected_dbs, turbo=args.turbo)

    X_path = OUT_DIR / "features_v8p_X.npy"
    y_path = OUT_DIR / "features_v8p_y.npy"

    np.save(X_path, X)
    np.save(y_path, y)

    print(f"\n✅ Guardado: {X_path}")
    print(f"✅ Guardado: {y_path}")


if __name__ == "__main__":
    main()