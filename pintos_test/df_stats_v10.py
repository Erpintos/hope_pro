#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DF_HZ STATS – Pintos V10
Genera estadísticas reales para calibrar DF_HZ sin reglas externas.
"""

import os
import numpy as np
import wfdb
from pintos_v10 import compute_df_hz_v10


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"
WINDOW = 4.0
STEP = 2.0
MAX_SECONDS = 500.0

EPISODES = [
    ("mitdb", "100", "NSR limpio / baseline"),
    ("mitdb", "105", "NSR + ruido"),
    ("mitdb", "108", "Ritmo rápido complicado"),
    ("mitdb", "207", "Arritmia ventricular"),
    ("mitdb", "209", "Arritmia supraventricular"),
    ("mitdb", "213", "Mixto / irregular"),
    ("mitdb", "231", "Ritmo raro 1"),
    ("mitdb", "232", "Ritmo raro 2"),
]


# ============================================================
# LOAD RECORD
# ============================================================

def load_record(db, rec):
    path = os.path.join(BASE_DIR, db, rec)

    if not os.path.exists(path + ".hea"):
        print(f"[WARN] No existe {path}.hea")
        return None, None

    record = wfdb.rdrecord(path)
    sig = record.p_signal[:, 0] if record.p_signal.ndim > 1 else record.p_signal
    return sig.astype(np.float32), float(record.fs)


# ============================================================
# EXTRACT DF_HZ VALUES
# ============================================================

def extract_df_values(db, rec):
    sig, fs = load_record(db, rec)
    if sig is None:
        return []

    max_samples = int(MAX_SECONDS * fs)
    if len(sig) > max_samples:
        sig = sig[:max_samples]

    duration = len(sig) / fs
    times = np.arange(WINDOW, duration + 1e-9, STEP)

    rows = []

    for t in times:
        i1 = int(t * fs)
        i0 = i1 - int(WINDOW * fs)
        w = sig[i0:i1]

        if len(w) < int(WINDOW * fs):
            continue

        r = compute_df_hz_v10(w, fs)

        rows.append({
            "t": float(t),
            "df_hz": float(r["df_hz"]),
            "conf": float(r["df_confidence"]),
            "rel_pow": float(r["df_rel_power"]),
            "flat": float(r["spectral_flatness"]),
        })

    return rows


# ============================================================
# STATS
# ============================================================

def compute_stats(values, key):
    arr = np.array([v[key] for v in values], dtype=np.float32)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def print_stats(label, values):
    print("\n" + "=" * 80)
    print(f"STATS DF_HZ – {label}")
    print("=" * 80)

    for key, name in [
        ("df_hz", "DF (Hz)"),
        ("conf", "Confianza"),
        ("rel_pow", "Rel Power"),
        ("flat", "Flatness"),
    ]:
        s = compute_stats(values, key)
        print(f"\n{name}:")
        print(f"  media      : {s['mean']:.3f}")
        print(f"  mediana    : {s['median']:.3f}")
        print(f"  std        : {s['std']:.3f}")
        print(f"  p05 - p95  : {s['p05']:.3f} – {s['p95']:.3f}")
        print(f"  p25 - p75  : {s['p25']:.3f} – {s['p75']:.3f}")
        print(f"  min - max  : {s['min']:.3f} – {s['max']:.3f}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("DF_HZ STATISTICS – Pintos V10")
    print("=" * 80)

    for db, rec, desc in EPISODES:
        label = f"{db} {rec} – {desc}"
        print("\n" + "-" * 80)
        print(f"Procesando {label}")
        print("-" * 80)

        vals = extract_df_values(db, rec)
        print_stats(label, vals)

    print("\n" + "=" * 80)
    print("FIN – DF_HZ STATISTICS")
    print("=" * 80)