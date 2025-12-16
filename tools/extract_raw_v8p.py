#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_raw_v8p.py
------------------
Genera el dataset crudo para la CNN V8P:
 - Ventanas de 8 s (2000 samples a 250 Hz)
 - Normalización z-score
 - Guarda raw_v8p_X.npy y raw_v8p_y.npy
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import wfdb
import scipy.signal

# ======================================================
# Config
# ======================================================
ROOT = Path(__file__).resolve().parents[1]

RAW_X_PATH = ROOT / "train" / "raw_v8p_X.npy"
RAW_Y_PATH = ROOT / "train" / "raw_v8p_y.npy"

RAW_X_PATH.parent.mkdir(parents=True, exist_ok=True)

DBS = [
    ("mitdb", list(range(100, 235))),
    ("vfdb", [str(i) for i in range(401, 430)]),
]

FS_TARGET = 250.0
WIN_SEC = 8.0
WIN_SAMPLES = int(WIN_SEC * FS_TARGET)

# Directorios donde buscar PhysioNet
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

# ======================================================
# Helpers
# ======================================================
def load_record(db, rec):
    for base in PHYSIONET_DIRS:
        p1 = base / db / str(rec)
        p2 = base / db / "1.0.0" / str(rec)
        for p in [p1, p2]:
            if p.with_suffix(".hea").exists():
                try:
                    sig, meta = wfdb.rdsamp(str(p), channels=[0])
                    return sig[:,0].astype(np.float32), float(meta["fs"])
                except:
                    continue
    raise FileNotFoundError(f"No encuentro {db}/{rec}")

def resample(sig, fs_in):
    if abs(fs_in - FS_TARGET) < 1:
        return sig
    new_len = int(len(sig) * FS_TARGET / fs_in)
    return scipy.signal.resample(sig, new_len).astype(np.float32)

def zscore(sig):
    m = float(np.mean(sig))
    s = float(np.std(sig) + 1e-9)
    return (sig - m) / s

# ======================================================
# Main
# ======================================================
def main():
    X = []
    y = []

    print("📦 Generando dataset RAW para CNN (V8P)...")

    for db, records in DBS:
        for rec in records:
            try:
                sig, fs = load_record(db, rec)
                sig = resample(sig, fs)

                # Etiqueta simple: MITDB = sano, VFDB = shock
                label = 0 if db == "mitdb" else 1

                # Ventanas 8s sin solape
                for i in range(0, len(sig) - WIN_SAMPLES, WIN_SAMPLES):
                    win = sig[i:i+WIN_SAMPLES]
                    if len(win) != WIN_SAMPLES:
                        continue
                    win = zscore(win)
                    X.append(win.reshape(WIN_SAMPLES, 1))
                    y.append(label)

            except Exception as e:
                print(f"❌ Error en {db}/{rec}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    print(f"✅ RAW generado: X.shape={X.shape}, y.shape={y.shape}")
    np.save(RAW_X_PATH, X)
    np.save(RAW_Y_PATH, y)

    print(f"💾 Guardado en:\n  {RAW_X_PATH}\n  {RAW_Y_PATH}")

if __name__ == "__main__":
    main()