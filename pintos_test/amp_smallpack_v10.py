#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AMP – SMALLPACK V10

Evalúa compute_amp_block_v10 sobre los mismos episodios de validación
(500 s, ventana 4 s, paso 2 s, puntos en t = 4, 6, 8, ..., 500).
"""

import os
from typing import List, Dict, Any, Tuple

import numpy as np
import wfdb

from pintos_v10 import compute_amp_block_v10


# =============================================================================
# CONFIG
# =============================================================================

BASE_DIR = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"

MAX_SECONDS = 500.0
WINDOW_SEC = 4.0
STEP_SEC = 2.0

EPISODES: List[Tuple[str, str, str]] = [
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

def load_record(db: str, rec: str) -> Tuple[np.ndarray, float]:
    db_dir = os.path.join(BASE_DIR, db)
    path = os.path.join(db_dir, rec)

    hea_path = path + ".hea"
    if not os.path.exists(hea_path):
        print(f"[WARN] No encuentro {hea_path}, salto {db} {rec}")
        return None, None

    record = wfdb.rdrecord(path)
    sig = record.p_signal

    if sig.ndim > 1:
        sig = sig[:, 0]

    fs = float(record.fs)
    return sig.astype(np.float32), fs


# =============================================================================
# EVALUATE AMP EN SMALLPACK
# =============================================================================

def eval_amp_episode(db: str, rec: str) -> List[Dict[str, Any]]:
    sig, fs = load_record(db, rec)
    if sig is None:
        return []

    max_samples = int(fs * MAX_SECONDS)
    if sig.shape[0] > max_samples:
        sig = sig[:max_samples]

    n = sig.shape[0]
    duration = n / fs

    # t_end va de 4 a MAX_SECONDS (incluido) en pasos de 2
    t_ends = np.arange(WINDOW_SEC, min(MAX_SECONDS, duration) + 1e-9, STEP_SEC)

    rows: List[Dict[str, Any]] = []

    for t_end in t_ends:
        i1 = int(t_end * fs)
        i0 = i1 - int(WINDOW_SEC * fs)
        if i0 < 0:
            continue
        if i1 > n:
            break

        w = sig[i0:i1]
        r = compute_amp_block_v10(w, fs=fs)

        row = {
            "t_sec": float(t_end),
            "amp_ptp_mv": float(r.get("amp_ptp_mv", 0.0)),
            "amp_iqr_mv": float(r.get("amp_iqr_mv", 0.0)),
            "amp_rms_mv": float(r.get("amp_rms_mv", 0.0)),
            "amp_median_mv": float(r.get("amp_median_mv", 0.0)),
            "is_valid": bool(r.get("is_valid", False)),
            "flags": list(r.get("flags", [])),
        }
        rows.append(row)

    return rows


# =============================================================================
# RESUMEN / STATS
# =============================================================================

def summarize_amp(results: List[Dict[str, Any]], label: str) -> None:
    if not results:
        print(f"\n--- {label}: SIN DATOS ---")
        return

    t_vals = [r["t_sec"] for r in results]
    ptp_vals = [r["amp_ptp_mv"] for r in results]
    iqr_vals = [r["amp_iqr_mv"] for r in results]
    rms_vals = [r["amp_rms_mv"] for r in results]
    med_vals = [r["amp_median_mv"] for r in results]
    valid_vals = [r["is_valid"] for r in results]
    all_flags = sum([r["flags"] for r in results], [])

    n_total = len(results)
    n_valid = sum(valid_vals)

    print("\n" + "=" * 80)
    print(f"STATS AMPLITUD – {label}")
    print("=" * 80)

    print(f"Puntos de tiempo totales : {n_total}")
    print(f"Puntos válidos           : {n_valid} ({100.0*n_valid/n_total:.1f}%)")

    def _stats(arr: List[float]) -> Dict[str, float]:
        v = np.array(arr, dtype=float)
        return {
            "min": float(np.min(v)),
            "max": float(np.max(v)),
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)),
        }

    s_ptp = _stats(ptp_vals)
    s_iqr = _stats(iqr_vals)
    s_rms = _stats(rms_vals)
    s_med = _stats(med_vals)

    print("\namp_ptp_mv (P95-P5) [mV]:")
    print(f"  min - max  : {s_ptp['min']:.4f} – {s_ptp['max']:.4f}")
    print(f"  media      : {s_ptp['mean']:.4f}")
    print(f"  mediana    : {s_ptp['median']:.4f}")
    print(f"  p05 - p95  : {s_ptp['p05']:.4f} – {s_ptp['p95']:.4f}")

    print("\namp_iqr_mv (P75-P25) [mV]:")
    print(f"  min - max  : {s_iqr['min']:.4f} – {s_iqr['max']:.4f}")
    print(f"  media      : {s_iqr['mean']:.4f}")
    print(f"  mediana    : {s_iqr['median']:.4f}")
    print(f"  p05 - p95  : {s_iqr['p05']:.4f} – {s_iqr['p95']:.4f}")

    print("\namp_rms_mv [mV]:")
    print(f"  min - max  : {s_rms['min']:.4f} – {s_rms['max']:.4f}")
    print(f"  media      : {s_rms['mean']:.4f}")
    print(f"  mediana    : {s_rms['median']:.4f}")
    print(f"  p05 - p95  : {s_rms['p05']:.4f} – {s_rms['p95']:.4f}")

    print("\namp_median_mv [mV]:")
    print(f"  min - max  : {s_med['min']:.4f} – {s_med['max']:.4f}")
    print(f"  media      : {s_med['mean']:.4f}")
    print(f"  mediana    : {s_med['median']:.4f}")
    print(f"  p05 - p95  : {s_med['p05']:.4f} – {s_med['p95']:.4f}")

    # Conteo de flags
    if all_flags:
        print("\nFlags más frecuentes:")
        from collections import Counter
        for flag, cnt in Counter(all_flags).most_common(10):
            print(f"  {flag:24s}: {cnt:4d}")
    else:
        print("\nFlags más frecuentes: -")

    # Muestra de los primeros 20 puntos
    print("\nMuestra de puntos (primeros 20):")
    print("  t(s) | amp_ptp | amp_iqr | amp_rms | amp_med | valid | flags")
    print("  ---------------------------------------------------------------")
    for r in results[:20]:
        flg = ",".join(r["flags"]) if r["flags"] else "-"
        print(
            f"{r['t_sec']:5.1f} | "
            f"{r['amp_ptp_mv']:7.4f} | "
            f"{r['amp_iqr_mv']:7.4f} | "
            f"{r['amp_rms_mv']:7.4f} | "
            f"{r['amp_median_mv']:7.4f} | "
            f"{str(r['is_valid']):5s} | {flg}"
        )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("AMPLITUD  – SMALLPACK V10")
    print("=" * 80)

    for db, rec, desc in EPISODES:
        label = f"{db} {rec} – {desc}"
        print("\n" + "-" * 80)
        print(f"Procesando {label}")
        print("-" * 80)

        results = eval_amp_episode(db, rec)
        summarize_amp(results, label)

    print("\n" + "=" * 80)
    print("FIN – AMPLITUD – SMALLPACK V10")
    print("=" * 80)