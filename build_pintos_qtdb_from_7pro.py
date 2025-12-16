#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
import pandas as pd
import wfdb

from player_7pro import (
    detect_r_peaks_neurokit_pro,
    detect_r_peaks_hamilton_pro,
    detect_r_peaks_pantompkins_pro,
    detect_r_peaks_christov_pro,
    detect_r_peaks_elgendi_pro,
    detect_r_peaks_engzee_pro,
    detect_r_peaks_gqrs_pro,
)

QTDB_PATH = "qtdb"
CSV_PATH = "pintos_qtdb_from_7pro.csv"

# Ventana alrededor del latido de referencia donde miramos candidatos
WIN_AROUND_REF_SEC = 0.40   # ±0.40 s
# Tolerancia para considerar que un candidato "acierta" el latido
TOL_MATCH_SEC = 0.05        # ±0.05 s


def list_qtdb_records():
    """
    Lista los registros de QTDB a partir de los .hea en la carpeta qtdb.
    """
    pattern = os.path.join(QTDB_PATH, "*.hea")
    hea_files = sorted(glob.glob(pattern))
    records = [os.path.splitext(os.path.basename(f))[0] for f in hea_files]
    return records


def load_qtdb_record(rec_id):
    """
    Carga señal y anotaciones de QTDB para un registro dado.
    Devuelve: signal (np.array), fs (float), beats_true (np.array de muestras)
    """
    base = os.path.join(QTDB_PATH, rec_id)

    # --- Señal: soportar todas las APIs raras de wfdb ---
    rec = wfdb.rdsamp(base)

    # Caso 1: tupla (p_signals, fields)
    if isinstance(rec, tuple):
        p_signals, fields = rec
        signal = p_signals[:, 0]

        # fields puede ser objeto o dict
        if isinstance(fields, dict):
            fs = float(fields.get("fs"))
        else:
            fs = float(getattr(fields, "fs"))

    # Caso 2: dict (formato viejo tipo {"p_signals":..., "fs":...})
    elif isinstance(rec, dict):
        if "p_signals" in rec:
            signal = rec["p_signals"][:, 0]
        else:
            signal = rec["sig"][:, 0]
        fs = float(rec["fs"])

    # Caso 3: objeto Record moderno
    else:
        try:
            signal = rec.p_signals[:, 0]
        except AttributeError:
            signal = rec.sig[:, 0]
        fs = float(rec.fs)

    # --- Anotaciones: probamos varias extensiones típicas de QTDB ---
    ann = None
    for ext in ["pu1", "q1c", "atr", "man"]:
        try:
            ann = wfdb.rdann(base, ext)
            break
        except Exception:
            continue

    if ann is None:
        raise FileNotFoundError(
            f"No se encontraron anotaciones para {rec_id} (pu1/q1c/atr/man)"
        )

    beats_true = np.asarray(ann.sample, dtype=int)

    return signal, fs, beats_true

def run_detectors(signal, fs):
    """
    Ejecuta los 7 detectores PRO y devuelve un dict con sus arrays de R-peaks.
    """
    return {
        "neurokit":    np.asarray(detect_r_peaks_neurokit_pro(signal, fs), dtype=int),
        "hamilton":    np.asarray(detect_r_peaks_hamilton_pro(signal, fs), dtype=int),
        "pantompkins": np.asarray(detect_r_peaks_pantompkins_pro(signal, fs), dtype=int),
        "christov":    np.asarray(detect_r_peaks_christov_pro(signal, fs), dtype=int),
        "elgendi":     np.asarray(detect_r_peaks_elgendi_pro(signal, fs), dtype=int),
        "engzee":      np.asarray(detect_r_peaks_engzee_pro(signal, fs), dtype=int),
        "gqrs":        np.asarray(detect_r_peaks_gqrs_pro(signal, fs), dtype=int),
    }


def min_abs_dist(c, arr):
    """
    Distancia mínima (en muestras) entre un candidato c y un array arr.
    Si arr está vacío, devuelve un valor grande.
    """
    if arr.size == 0:
        return 10**9
    return int(np.min(np.abs(arr - c)))


def build_dataset_qtdb():
    records = list_qtdb_records()
    if not records:
        print(f"⚠️ No se encontraron registros en {QTDB_PATH}.")
        return

    rows = []

    print("=== Construyendo dataset Pintos desde 7 PRO en QTDB ===")
    print(f"Registros encontrados: {len(records)}")

    for rec_id in records:
        print(f"\n>>> Procesando QTDB {rec_id} ...")
        try:
            signal, fs, beats_true = load_qtdb_record(rec_id)
        except Exception as e:
            print(f"  ⚠️ No se pudo cargar {rec_id}: {e}")
            continue

        if beats_true.size == 0:
            print("  ⚠️ Sin latidos de referencia en anotaciones, se salta.")
            continue

        # Ejecutamos los 7 detectores PRO
        dets = run_detectors(signal, fs)

        win_samples = int(WIN_AROUND_REF_SEC * fs)
        tol_samples = int(TOL_MATCH_SEC * fs)

        # Construimos candidatos SOLO alrededor de los latidos anotados
        candidates = {}  # sample -> ref_sample más cercano

        for ref in beats_true:
            left = max(0, ref - win_samples)
            right = ref + win_samples

            for name, arr in dets.items():
                if arr.size == 0:
                    continue
                mask = (arr >= left) & (arr <= right)
                in_win = arr[mask]
                for c in in_win:
                    if c not in candidates:
                        candidates[c] = ref
                    else:
                        # Si ya estaba, lo dejamos con el ref más cercano
                        if abs(candidates[c] - c) > abs(ref - c):
                            candidates[c] = ref

        if not candidates:
            print("  ⚠️ Ningún candidato cerca de latidos de referencia, se salta registro.")
            continue

        # Generamos filas
        for c, ref in sorted(candidates.items()):
            dist_ref = c - ref
            y_true = 1 if abs(dist_ref) <= tol_samples else 0

            # distancias a cada detector
            d_ham = min_abs_dist(c, dets["hamilton"])
            d_neu = min_abs_dist(c, dets["neurokit"])
            d_pan = min_abs_dist(c, dets["pantompkins"])
            d_chr = min_abs_dist(c, dets["christov"])
            d_elg = min_abs_dist(c, dets["elgendi"])
            d_eng = min_abs_dist(c, dets["engzee"])
            d_gqr = min_abs_dist(c, dets["gqrs"])

            hit_ham = int(d_ham <= tol_samples)
            hit_neu = int(d_neu <= tol_samples)
            hit_pan = int(d_pan <= tol_samples)
            hit_chr = int(d_chr <= tol_samples)
            hit_elg = int(d_elg <= tol_samples)
            hit_eng = int(d_eng <= tol_samples)
            hit_gqr = int(d_gqr <= tol_samples)

            n_votes = (
                hit_ham + hit_neu + hit_pan +
                hit_chr + hit_elg + hit_eng + hit_gqr
            )

            rows.append({
                "rec_id": rec_id,
                "sample": int(c),
                "ref_sample": int(ref),
                "y": int(y_true),
                "dist_ref": float(dist_ref / fs),

                "d_hamilton": float(d_ham / fs),
                "d_neurokit": float(d_neu / fs),
                "d_pantompkins": float(d_pan / fs),
                "d_christov": float(d_chr / fs),
                "d_elgendi": float(d_elg / fs),
                "d_engzee": float(d_eng / fs),
                "d_gqrs": float(d_gqr / fs),

                "hit_hamilton": hit_ham,
                "hit_neurokit": hit_neu,
                "hit_pantompkins": hit_pan,
                "hit_christov": hit_chr,
                "hit_elgendi": hit_elg,
                "hit_engzee": hit_eng,
                "hit_gqrs": hit_gqr,

                "n_votes": n_votes,
            })

    if not rows:
        print("⚠️ No se generaron filas. Revisa QTDB y los detectores PRO.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"\n✅ Dataset guardado en {CSV_PATH}")
    print(f"   Filas: {len(df)}  |  Positivos (y=1): {df['y'].sum()}  |  Negativos (y=0): {(df['y'] == 0).sum()}")
    

if __name__ == "__main__":
    build_dataset_qtdb()