#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEST SOLO SPEC_POWER 4–10 Hz – SMALLPACK V10
Valida y calibra el parámetro spec_power_4_10 de compute_spec_power_4_10
usando las mismas bases de referencia que DF_HZ.

Ventana: 4 s
Paso:    2 s
Max:     500 s por episodio
"""

import os
import numpy as np
import wfdb

from pintos_v10 import compute_spec_power_4_10


# ==============================================================================
# CONFIG
# ==============================================================================

BASE_DIR = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"

MAX_SECONDS = 500.0
WINDOW_SEC = 4.0
STEP_SEC = 2.0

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


# ==============================================================================
# LOAD RECORD
# ==============================================================================

def load_record(db: str, rec: str):
    """
    Carga un episodio PhysioNet desde BASE_DIR/db/rec.*
    Devuelve (signal, fs) o (None, None) si no existe.
    """
    db_dir = os.path.join(BASE_DIR, db)
    path = os.path.join(db_dir, rec)

    hea_path = path + ".hea"
    if not os.path.exists(hea_path):
        print(f"[WARN] No encuentro {hea_path}, salto {db} {rec}")
        return None, None

    record = wfdb.rdrecord(path)
    sig = record.p_signal

    # Usar canal 0 siempre
    if sig.ndim > 1:
        sig = sig[:, 0]

    fs = float(record.fs)
    return sig.astype(np.float32), fs


# ==============================================================================
# EVALUATE SPEC_POWER SOLO
# ==============================================================================

def evaluate_episode_spec_only(db: str, rec: str):
    """
    Recorre el episodio en ventanas de 4 s cada 2 s (hasta 500 s)
    y calcula spec_power_4_10 en cada punto de tiempo.
    """
    sig, fs = load_record(db, rec)
    if sig is None:
        return []

    # recortar a MAX_SECONDS
    max_samples = int(fs * MAX_SECONDS)
    if sig.shape[0] > max_samples:
        sig = sig[:max_samples]

    duration = sig.shape[0] / fs
    if duration < WINDOW_SEC:
        return []

    window_samples = int(WINDOW_SEC * fs)

    # t son los tiempos donde termina la ventana [t-4, t]
    t_points = np.arange(WINDOW_SEC, duration + 1e-9, STEP_SEC)

    rows = []
    for t in t_points:
        i1 = int(t * fs)
        i0 = i1 - window_samples
        if i0 < 0 or i1 > sig.shape[0]:
            continue

        w = sig[i0:i1]
        if w.shape[0] < window_samples:
            continue

        r = compute_spec_power_4_10(w, fs)

        spec = r.get("spec_power_4_10", 0.0)
        band_total = r.get("band_power_total", 0.0)
        band_fv = r.get("band_power_fv", 0.0)
        is_valid = r.get("is_valid_spec", False)
        flags = r.get("flags", [])

        row = {
            "t": float(t),
            "spec_power_4_10": float(spec),        # %
            "band_power_total": float(band_total),
            "band_power_fv": float(band_fv),
            "valid_spec": bool(is_valid),
            "flags": list(flags),
        }
        rows.append(row)

    return rows


# ==============================================================================
# SUMMARY SPEC_POWER
# ==============================================================================

def summarize_spec(results, label: str):
    if not results:
        print("\n" + "=" * 80)
        print(f"STATS SPEC_POWER – {label}")
        print("=" * 80)
        print("SIN DATOS\n")
        return

    spec_vals_all = np.array([r["spec_power_4_10"] for r in results], dtype=float)
    total_vals_all = np.array([r["band_power_total"] for r in results], dtype=float)
    fv_vals_all = np.array([r["band_power_fv"] for r in results], dtype=float)
    valid_mask = np.array([r["valid_spec"] for r in results], dtype=bool)

    spec_vals = spec_vals_all[valid_mask] if np.any(valid_mask) else spec_vals_all

    n_total = len(results)
    n_valid = int(valid_mask.sum())

    print("\n" + "=" * 80)
    print(f"STATS SPEC_POWER 4–10 Hz – {label}")
    print("=" * 80)

    print(f"\nPuntos de tiempo totales : {n_total}")
    print(f"Puntos válidos           : {n_valid} ({100.0 * n_valid / n_total:.1f}%)")

    # Rangos básicos
    print("\nSpecPower 4–10 Hz (%):")
    print(f"  min - max  : {spec_vals.min():5.1f} – {spec_vals.max():5.1f}")
    print(f"  media      : {spec_vals.mean():5.1f}")
    print(f"  mediana    : {np.median(spec_vals):5.1f}")

    print("\nBand Power total (0.5–30 Hz):")
    print(f"  min - max  : {total_vals_all.min():.3e} – {total_vals_all.max():.3e}")

    print("\nBand Power 4–10 Hz:")
    print(f"  min - max  : {fv_vals_all.min():.3e} – {fv_vals_all.max():.3e}")

    # Distribución simple de rangos de SpecPower
    bins = [0, 5, 10, 25, 50, 75, 100]
    labels = [
        "0–5%",
        "5–10%",
        "10–25%",
        "25–50%",
        "50–75%",
        "75–100%",
    ]
    hist, _ = np.histogram(spec_vals, bins=bins)
    print("\nDistribución SpecPower (válidos):")
    for lbl, cnt in zip(labels, hist):
        print(f"  {lbl:7s}: {cnt:4d}")

    # Contar flags más frecuentes
    flag_counter = {}
    for r in results:
        for fl in r["flags"]:
            flag_counter[fl] = flag_counter.get(fl, 0) + 1

    if flag_counter:
        print("\nFlags más frecuentes:")
        for fl, cnt in sorted(flag_counter.items(), key=lambda x: -x[1]):
            print(f"  {fl:22s}: {cnt:4d}")

    # Muestra de puntos
    print("\nMuestra de puntos (primeros 20):")
    print("  t(s)  | spec% | band_fv   | band_tot  | valid | flags")
    print("  --------------------------------------------------------------")
    for r in results[:20]:
        flags_str = ",".join(r["flags"]) if r["flags"] else "-"
        print(
            f"{r['t']:6.1f} | "
            f"{r['spec_power_4_10']:5.1f} | "
            f"{r['band_power_fv']:8.3e} | "
            f"{r['band_power_total']:8.3e} | "
            f"{str(r['valid_spec']):5s} | {flags_str}"
        )


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("SPEC_POWER 4–10 Hz – SMALLPACK V10")
    print("=" * 80)

    for db, rec, desc in EPISODES:
        label = f"{db} {rec} – {desc}"
        print("\n" + "-" * 80)
        print(f"Procesando {label}")
        print("-" * 80)

        results = evaluate_episode_spec_only(db, rec)
        summarize_spec(results, label)

    print("\n" + "=" * 80)
    print("FIN – SPEC_POWER 4–10 Hz – SMALLPACK V10")
    print("=" * 80)