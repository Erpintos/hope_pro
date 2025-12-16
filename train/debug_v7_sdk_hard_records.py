#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Debug rápido Pintos_V7 SDK sobre varios registros duros.
Salida compacta: por cada record, si hay SHOCK o NO_SHOCK y en qué segundo.
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.engine_v7 import PintosSDK

DB_ROOT = ROOT / "data" / "physionet"

HARD_RECORDS = [
    ("MITBIH", "200"),
    ("MITBIH", "203"),
    ("MITBIH", "207"),
    ("MITBIH", "208"),
    ("MITBIH", "106"),
    ("MITBIH", "118"),
    ("AFDB",   "04015"),
    ("VFDB",   "418"),
    ("VFDB",   "419"),
    ("VFDB",   "420"),
    ("VFDB",   "421"),
    ("VFDB",   "423"),
    ("VFDB",   "424"),
    ("VFDB",   "425"),
]

DB_MAP = {
    "MITBIH": "mitdb",
    "AFDB":   "afdb",
    "VFDB":   "vfdb",
}

def load_record(db, rec, fs_target=250.0):
    folder = DB_MAP.get(db, db.lower())
    base = DB_ROOT / folder

    # Busca 200.hea, 1.0.0/200.hea, etc.
    candidates = list(base.rglob(f"{rec}.hea"))
    if not candidates:
        raise FileNotFoundError(f"No encuentro {db}/{rec} en {base}")
    path = candidates[0].with_suffix("")

    sig, meta = wfdb.rdsamp(str(path), channels=[0])
    fs_orig = float(meta["fs"])
    sig = sig[:, 0].astype(np.float32)

    if abs(fs_orig - fs_target) > 1.0:
        import scipy.signal
        new_len = int(len(sig) * fs_target / fs_orig)
        sig = scipy.signal.resample(sig, new_len)
        fs = fs_target
    else:
        fs = fs_orig

    return sig, fs

def simulate_record(sdk: PintosSDK, db: str, rec: str,
                    win_sec: float = 8.0, step_sec: float = 0.5):
    sig, fs = load_record(db, rec)
    win_samples = int(win_sec * fs)
    step_samples = int(step_sec * fs)

    sdk.reset()
    shock_time = None

    for start in range(0, len(sig) - win_samples, step_samples):
        segment = sig[start : start + win_samples]
        t_center = (start + win_samples / 2) / fs

        out = sdk.analyze(segment, t_now=t_center)

        if out.get("decision") == "SHOCK_ADVISED":
            shock_time = t_center
            break

    return shock_time

def main():
    sdk = PintosSDK(debug=False)

    print("\n📊 Resumen Pintos_V7 en registros duros:")
    for db, rec in HARD_RECORDS:
        try:
            t = simulate_record(sdk, db, rec)
        except FileNotFoundError as e:
            print(f"  {db}/{rec}: ⚠️ {e}")
            continue
        except Exception as e:
            print(f"  {db}/{rec}: ❌ Error {e}")
            continue

        if t is None:
            print(f"  {db}/{rec}: ✅ NO_SHOCK (sin disparo)")
        else:
            print(f"  {db}/{rec}: ⚡ SHOCK a t={t:.1f}s")

if __name__ == "__main__":
    main()