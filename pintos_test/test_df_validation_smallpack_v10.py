#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEST SOLO DF_HZ – SMALLPACK V10
Versión para ver DF en los primeros 500 s:
- DF calculado con ventanas de WINDOW_SEC (por defecto 4 s)
- Muestreo cada STEP_SEC (por defecto 2 s):
    t = 4, 6, 8, 10, ..., 500  (si WINDOW_SEC=4 y STEP_SEC=2)
"""

import os
import numpy as np
import wfdb
from pintos_v10 import compute_df_hz_v10


# =============================================================================
# CONFIG
# =============================================================================

# Ruta real de tus bases
BASE_DIR = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"

MAX_SECONDS = 500.0      # recorte por episodio

WINDOW_SEC = 4.0         # longitud de ventana para calcular DF (cámbialo a 2.0 si quieres)
STEP_SEC = 2.0           # separación entre puntos de tiempo de salida (2 → 4,6,8,...; 4 → 4,8,12,...)

# Episodios de validación DF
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

def load_record(db, rec):
    """
    Carga un episodio PhysioNet desde /physionet/db/rec.*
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


# =============================================================================
# EVALUATE DF SOLO
# =============================================================================

def evaluate_episode_df_only(db, rec):
    sig, fs = load_record(db, rec)
    if sig is None:
        return []

    # Recortar a MAX_SECONDS
    max_samples = int(fs * MAX_SECONDS)
    if sig.shape[0] > max_samples:
        sig = sig[:max_samples]

    duration = sig.shape[0] / fs   # duración real tras recorte

    # Rejilla de tiempos en segundos donde queremos un DF
    # t_sec = 2,4,6,... o 4,8,12,... según STEP_SEC
    # Solo usamos tiempos t_sec donde hay al menos WINDOW_SEC segundos previos
    t_secs = np.arange(STEP_SEC, duration + 1e-9, STEP_SEC)

    rows = []

    for t_sec in t_secs:
        i1 = int(t_sec * fs)
        i0 = i1 - int(WINDOW_SEC * fs)

        # Si todavía no hay suficientes muestras para una ventana completa, saltamos
        if i0 < 0:
            continue

        w = sig[i0:i1]
        if w.shape[0] < int(WINDOW_SEC * fs):
            continue

        r = compute_df_hz_v10(w, fs)

        df_hz      = r["df_hz"]
        conf       = r["df_confidence"]
        rel_power  = r["df_rel_power"]
        flatness   = r["spectral_flatness"]
        is_valid_df = r["is_valid_df"]
        df_tag     = r["df_tag"]

        row = {
            "t_sec": float(t_sec),         # instante de referencia en segundos
            "df_hz": float(df_hz),
            "conf": float(conf),
            "rel_pow": float(rel_power),
            "flatness": float(flatness),
            "valid": bool(is_valid_df),
            "df_tag": df_tag,
        }

        rows.append(row)

    return rows


# =============================================================================
# SUMMARY DF
# =============================================================================

def summarize_df(results, label):
    if not results:
        print(f"\n--- {label}: SIN DATOS ---")
        return

    df = results  # lista de dicts

    df_hz_vals = [r["df_hz"] for r in df]
    conf_vals = [r["conf"] for r in df]
    rel_vals = [r["rel_pow"] for r in df]
    flat_vals = [r["flatness"] for r in df]
    valid_vals = [r["valid"] for r in df]
    tags = [r["df_tag"] for r in df]

    n_total = len(df)
    n_valid = sum(valid_vals)

    print("\n" + "=" * 80)
    print(f"RESUMEN DF_HZ – {label}")
    print("=" * 80)

    print(f"Puntos de tiempo totales : {n_total}")
    print(f"Puntos válidos           : {n_valid} ({100*n_valid/n_total:.1f}%)")

    print("\nRango df_hz      : {:.2f} – {:.2f} Hz".format(min(df_hz_vals), max(df_hz_vals)))
    print("Rango confianza  : {:.2f} – {:.2f}".format(min(conf_vals), max(conf_vals)))
    print("Rango rel_power  : {:.2f} – {:.2f}".format(min(rel_vals), max(rel_vals)))
    print("Rango flatness   : {:.3f} – {:.3f}".format(min(flat_vals), max(flat_vals)))

    # Distribución de etiquetas DF
    print("\nDistribución de df_tag:")
    tag_count = {}
    for t in tags:
        tag_count[t] = tag_count.get(t, 0) + 1
    for tag, cnt in sorted(tag_count.items(), key=lambda x: -x[1]):
        print(f"  {tag:24s}: {cnt:4d}")

    # Muestra de primeras N filas
    N_SHOW = 20
    print(f"\nMuestra de puntos (primeros {min(N_SHOW, n_total)}):")
    print("  t(s)  | df_hz | conf | rel_pow | flat | valid | df_tag")
    print("  ----------------------------------------------------------------------")
    for r in df[:N_SHOW]:
        print(f"{r['t_sec']:6.1f} | {r['df_hz']:5.2f} | {r['conf']:5.2f} | "
              f"{r['rel_pow']:7.3f} | {r['flatness']:5.3f} | {str(r['valid']):5s} | {r['df_tag']}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("TEST DF_HZ – SMALLPACK V10")
    print("=" * 80)

    for db, rec, desc in EPISODES:
        label = f"{db} {rec} – {desc}"
        print("\n" + "-" * 80)
        print(f"Procesando {label}")
        print("-" * 80)

        results = evaluate_episode_df_only(db, rec)
        summarize_df(results, label)

    print("\n" + "=" * 80)
    print("FIN TEST DF_HZ – SMALLPACK V10")
    print("=" * 80)