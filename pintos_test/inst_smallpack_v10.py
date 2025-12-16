#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
INSTABILITY (VAN) – SMALLPACK V10
Usa compute_instability_van_v10 sobre los mismos episodios que DF/SpecPower/Amp,
con ventanas de 4 s y puntos cada 2 s (4–500 s → 249 puntos).
"""

import os
from typing import List, Dict, Any

import numpy as np
import wfdb

from pintos_v10 import compute_instability_van_v10

# =============================================================================
# CONFIG
# =============================================================================

BASE_DIR = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"
MAX_SECONDS = 500.0
WINDOW_SEC = 4.0
STEP_SEC = 2.0
SEGMENT_DURATION_SEC = 1.0  # VAN por segmentos de 1 s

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


# =============================================================================
# LOAD RECORD
# =============================================================================

def load_record(db: str, rec: str):
    db_dir = os.path.join(BASE_DIR, db)
    path = os.path.join(db_dir, rec)

    hea_path = path + ".hea"
    if not os.path.exists(hea_path):
        print(f"[WARN] No encuentro {hea_path}, salto {db} {rec}")
        return None, None

    record = wfdb.rdrecord(path)
    sig = record.p_signal

    # Usar canal 0
    if sig.ndim > 1:
        sig = sig[:, 0]

    fs = float(record.fs)
    sig = sig.astype(np.float32)

    # recortar a MAX_SECONDS
    max_samples = int(fs * MAX_SECONDS)
    if sig.shape[0] > max_samples:
        sig = sig[:max_samples]

    return sig, fs


# =============================================================================
# EVALUATE VAN EN UN EPISODIO
# =============================================================================

def evaluate_instability_episode(db: str, rec: str) -> List[Dict[str, Any]]:
    sig, fs = load_record(db, rec)
    if sig is None:
        return []

    duration = sig.shape[0] / fs

    # Puntos de tiempo: 4, 6, 8, ... hasta <= duration (máx 500 s)
    t_points = np.arange(WINDOW_SEC, min(duration, MAX_SECONDS) + 1e-9, STEP_SEC)

    rows: List[Dict[str, Any]] = []
    win_samples = int(WINDOW_SEC * fs)

    for t in t_points:
        end_idx = int(t * fs)
        start_idx = end_idx - win_samples
        if start_idx < 0:
            continue

        w = sig[start_idx:end_idx]
        if w.size < win_samples:
            continue

        r = compute_instability_van_v10(
            ecg_window=w,
            fs=fs,
            segment_duration_sec=SEGMENT_DURATION_SEC,
        )

        row = {
            "t": float(t),
            "van_index": float(r["van_index"]),
            "mean_amp": float(r["mean_segment_amp_mv"]),
            "std_amp": float(r["std_segment_amp_mv"]),
            "segment_count": int(r["segment_count"]),
            "is_valid": bool(r["is_valid"]),
            "flags": list(r.get("flags", [])),
        }
        rows.append(row)

    return rows


# =============================================================================
# SUMMARY
# =============================================================================

def _summary_stats(arr: np.ndarray):
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def summarize_instability(results: List[Dict[str, Any]], label: str):
    print("\n" + "=" * 80)
    print(f"STATS INSTABILITY (VAN) – {label}")
    print("=" * 80)

    n_total = len(results)
    if n_total == 0:
        print("Sin datos (0 puntos de tiempo).")
        return

    valid_rows = [r for r in results if r["is_valid"]]
    n_valid = len(valid_rows)

    print(f"Puntos de tiempo totales : {n_total}")
    print(f"Puntos válidos           : {n_valid} ({100.0 * n_valid / n_total:.1f}%)")

    if n_valid == 0:
        print("\nNo hay puntos válidos para estadísticas.")
        return

    van_vals = np.array([r["van_index"] for r in valid_rows], dtype=float)
    mean_amp_vals = np.array([r["mean_amp"] for r in valid_rows], dtype=float)

    van_stats = _summary_stats(van_vals)
    amp_stats = _summary_stats(mean_amp_vals)

    print("\nvan_index:")
    print(f"  min - max  : {van_stats['min']:.4f} – {van_stats['max']:.4f}")
    print(f"  media      : {van_stats['mean']:.4f}")
    print(f"  mediana    : {van_stats['median']:.4f}")
    print(f"  p05 - p95  : {van_stats['p05']:.4f} – {van_stats['p95']:.4f}")

    print("\nmean_segment_amp_mv [mV]:")
    print(f"  min - max  : {amp_stats['min']:.4f} – {amp_stats['max']:.4f}")
    print(f"  media      : {amp_stats['mean']:.4f}")
    print(f"  mediana    : {amp_stats['median']:.4f}")
    print(f"  p05 - p95  : {amp_stats['p05']:.4f} – {amp_stats['p95']:.4f}")

    # Flags
    flag_counter: Dict[str, int] = {}
    for r in results:
        for f in r.get("flags", []):
            flag_counter[f] = flag_counter.get(f, 0) + 1

    if flag_counter:
        print("\nFlags más frecuentes:")
        for f, cnt in sorted(flag_counter.items(), key=lambda x: -x[1]):
            print(f"  {f:24s}: {cnt:4d}")
    else:
        print("\nFlags más frecuentes: -")

    # Muestra
    print("\nMuestra de puntos (primeros 20):")
    print("  t(s) | van    | mean_amp | std_amp | segs | valid | flags")
    print("  ---------------------------------------------------------------")
    for r in results[:20]:
        flags_str = ",".join(r["flags"]) if r["flags"] else "-"
        print(
            f"{r['t']:5.1f} | "
            f"{r['van_index']:6.4f} | "
            f"{r['mean_amp']:8.4f} | "
            f"{r['std_amp']:7.4f} | "
            f"{r['segment_count']:4d} | "
            f"{str(r['is_valid']):5s} | "
            f"{flags_str}"
        )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("INSTABILITY (VAN) – SMALLPACK V10")
    print("=" * 80)

    for db, rec, desc in EPISODES:
        label = f"{db} {rec} – {desc}"
        print("\n" + "-" * 80)
        print(f"Procesando {label}")
        print("-" * 80)

        results = evaluate_instability_episode(db, rec)
        summarize_instability(results, label)

    print("\n" + "=" * 80)
    print("FIN – INSTABILITY (VAN) – SMALLPACK V10")
    print("=" * 80)