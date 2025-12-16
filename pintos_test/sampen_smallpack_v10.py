#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from typing import List, Tuple, Dict, Any

import numpy as np
import wfdb

from pintos_v10 import compute_sampen_v10

# ==============================================================================
# CONFIGURACIÓN SMALLPACK – SAMPEN – Pintos V10
# ==============================================================================

# Ajusta esta ruta si tu MITDB está en otro sitio
MITDB_PATH = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet/mitdb"

# Registros que ya estamos usando en el SMALLPACK
SMALLPACK_RECS: List[Tuple[str, str]] = [
    ("100", "NSR limpio / baseline"),
    ("105", "NSR + ruido"),
    ("108", "Ritmo rápido complicado"),
    ("207", "Arritmia ventricular"),
    ("209", "Arritmia supraventricular"),
    ("213", "Mixto / irregular"),
    ("231", "Ritmo raro 1"),
    ("232", "Ritmo raro 2"),
]

WIN_SEC = 4.0   # duración ventana
STEP_SEC = 2.0  # salto entre ventanas
MAX_T_SEC = 500.0  # hasta 500 s como en el resto de parámetros


# ==============================================================================
# HELPERS
# ==============================================================================

def load_mitdb_signal(record_name: str) -> Tuple[np.ndarray, float]:
    """
    Carga el primer canal del registro MITDB y devuelve (ecg_mv, fs).
    """
    rec_path = os.path.join(MITDB_PATH, record_name)
    rec = wfdb.rdrecord(rec_path)
    fs = float(rec.fs)

    # suponemos canal 0 como lead principal (como en otros tests)
    sig = rec.p_signal[:, 0].astype(float)

    return sig, fs


def sliding_windows_indices(fs: float,
                            win_sec: float,
                            step_sec: float,
                            max_t_sec: float) -> List[Tuple[int, int, float]]:
    """
    Devuelve lista de (start_idx, end_idx, t_center_s) para ventanas
    de win_sec, avanzando step_sec, hasta max_t_sec.
    t_center_s lo ponemos como final de ventana (4, 6, 8, ..., 500).
    """
    win_samples = int(win_sec * fs)
    step_samples = int(step_sec * fs)
    max_samples = int(max_t_sec * fs)

    indices: List[Tuple[int, int, float]] = []
    start = 0
    while True:
        end = start + win_samples
        if end > max_samples or end >  len_sig_global:
            break
        t_center = end / fs  # tiempo "t(s)" como el borde derecho (4,6,8,...)
        indices.append((start, end, t_center))
        start += step_samples

    return indices


def compute_sampen_over_record(ecg: np.ndarray,
                               fs: float) -> List[Dict[str, Any]]:
    """
    Aplica compute_sampen_v10 en ventanas deslizantes sobre todo el episodio.
    """
    global len_sig_global
    len_sig_global = ecg.size

    win_idx = sliding_windows_indices(fs, WIN_SEC, STEP_SEC, MAX_T_SEC)
    results: List[Dict[str, Any]] = []

    for (start, end, t_center) in win_idx:
        seg = ecg[start:end]

        res = compute_sampen_v10(seg, m=2, r_factor=0.20)
        out = {
            "t_sec": float(round(t_center, 1)),
            "sampen": res.get("sampen", 0.0),
            "n_points": res.get("n_points", 0),
            "sigma_input_mv": res.get("sigma_input_mv", 0.0),
            "matches_m": res.get("matches_m", 0),
            "matches_m1": res.get("matches_m1", 0),
            "is_valid": bool(res.get("is_valid", False)),
            "flags": res.get("flags", []),
        }
        results.append(out)

    return results


def describe_sampen(results: List[Dict[str, Any]], rec_name: str, rec_desc: str):
    """
    Saca estadísticos de SAMPEN sobre las ventanas válidas.
    """
    if not results:
        print("No hay resultados.")
        return

    vals = np.array([r["sampen"] for r in results if r["is_valid"]], dtype=float)
    valid_mask = np.array([r["is_valid"] for r in results], dtype=bool)

    total_points = len(results)
    valid_points = int(np.sum(valid_mask))
    valid_ratio = 100.0 * valid_points / total_points if total_points > 0 else 0.0

    print("")
    print("=" * 80)
    print(f"STATS SAMPEN – mitdb {rec_name} – {rec_desc}")
    print("=" * 80)

    print(f"Puntos de tiempo totales : {total_points}")
    print(f"Puntos válidos           : {valid_points} ({valid_ratio:.1f}%)")
    print("")

    if valid_points == 0:
        print("No hay puntos válidos de SAMPEN.")
        return

    # estadísticos básicos
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))
    mean_val = float(np.mean(vals))
    med_val = float(np.median(vals))
    p05, p25, p75, p95 = np.percentile(vals, [5, 25, 75, 95])

    print("SAMPEN:")
    print(f"  min - max  : {min_val:.4f} – {max_val:.4f}")
    print(f"  media      : {mean_val:.4f}")
    print(f"  mediana    : {med_val:.4f}")
    print(f"  p05 - p95  : {p05:.4f} – {p95:.4f}")
    print(f"  p25 - p75  : {p25:.4f} – {p75:.4f}")
    print("")

    # Distribución en rangos (a ojo, pero útil)
    bins = [0.0, 0.3, 0.7, 1.5, 3.0]
    labels = ["0–0.3", "0.3–0.7", "0.7–1.5", "1.5–3.0"]
    counts = [0] * (len(bins) - 1)

    for v in vals:
        for i in range(len(bins) - 1):
            if bins[i] <= v < bins[i+1]:
                counts[i] += 1
                break

    print("Distribución SAMPEN (válidos):")
    for label, c in zip(labels, counts):
        print(f"  {label:<8}: {c:4d}")
    print("")

    # Flags frecuentes
    flag_counter: Dict[str, int] = {}
    for r in results:
        for fl in r["flags"]:
            flag_counter[fl] = flag_counter.get(fl, 0) + 1

    if flag_counter:
        print("Flags más frecuentes:")
        for fl, c in sorted(flag_counter.items(), key=lambda x: -x[1]):
            print(f"  {fl:<24}: {c:4d}")
        print("")

    # Muestra primeros 20 puntos
    print("Muestra de puntos (primeros 20):")
    print("  t(s)  | sampen | n_pts | sigma  | match_m | match_m1 | valid | flags")
    print("  ---------------------------------------------------------------------------")
    for r in results[:20]:
        t = r["t_sec"]
        sp = r["sampen"]
        npts = r["n_points"]
        sigma = r["sigma_input_mv"]
        m0 = r["matches_m"]
        m1 = r["matches_m1"]
        valid = r["is_valid"]
        flags = r["flags"]
        flags_str = "-" if not flags else ",".join(flags)
        print(f"{t:6.1f} | {sp:6.4f} | {npts:5d} | {sigma:6.4f} |"
              f" {m0:7d} | {m1:8d} | {str(valid):5s} | {flags_str}")

    print("")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    print("")
    print("=" * 80)
    print("SAMPEN – SMALLPACK V10")
    print("=" * 80)

    for rec_name, rec_desc in SMALLPACK_RECS:
        print("-" * 80)
        print(f"Procesando mitdb {rec_name} – {rec_desc}")
        print("-" * 80)

        ecg, fs = load_mitdb_signal(rec_name)
        results = compute_sampen_over_record(ecg, fs)
        describe_sampen(results, rec_name, rec_desc)

    print("=" * 80)
    print("FIN – SAMPEN – SMALLPACK V10")
    print("=" * 80)
    print("")


if __name__ == "__main__":
    main()