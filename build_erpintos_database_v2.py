"""
build_erpintos_database_v2.py
Genera el dataset completo para Erpintos v2 usando:
 - MIT-BIH Arrhythmia Database (48 registros)
 - QT Database (QTDB, 10 registros “sel”)
Produce: erpintos_dataset_v2.csv
"""

import numpy as np
import pandas as pd
import wfdb
import os   # 👈 añade esto

from erpintos_features import build_features_for_record
from mmd_aamt_lite import run_mmdlite
from dmacs_sqi_lite import run_dmacslite
from detector_lite_5players import (
    detect_r_peaks_neurokitlite,
    detect_r_peaks_gilbertlite,
    detect_r_peaks_christovlite,
)

MITBIH_RECORDS = [
    "100","101","102","103","104","105","106","107","108","109",
    "111","112","113","114","115","116","117","118",
    "119","121","122","123","124","200","201","202","203","205",
    "207","208","209","210","212","213","214","215","217","219",
    "220","221","222","223","228","230","231","232","233","234"
]

def discover_qtdb_records():
    files = os.listdir("qtdb")
    recs = set()
    for f in files:
        if f.startswith("sel"):
            recs.add(f.split(".")[0])  # "sel100" de "sel100.dat"
    return sorted(recs)

QTDB_RECORDS = discover_qtdb_records()

QTDB_BEAT_SYMBOLS = ['N','L','R','/','A','a','J','e']


# =====================================================
# 2) CARGA DE SEÑAL + ANOTACIONES
# =====================================================

def load_signal_and_ann_mitbih(rec_id: str):
    rec = wfdb.rdrecord(f"mitbih/{rec_id}")
    ann = wfdb.rdann(f"mitbih/{rec_id}", "atr")

    signal = rec.p_signal[:, 0].astype(float)
    fs = rec.fs

    beats = [
        int(s) for s, sym in zip(ann.sample, ann.symbol)
        if sym in ["N","L","R","V","/","A","a","J","e","E","F"]
    ]
    return signal, fs, np.array(beats, dtype=int)


def load_signal_and_ann_qtdb(rec_id: str):
    """
    ✔ Usamos anotador “q1c” (consenso expertos) = R-peaks reales.
    """
    rec = wfdb.rdrecord(f"qtdb/{rec_id}")
    ann = wfdb.rdann(f"qtdb/{rec_id}", "q1c")

    signal = rec.p_signal[:, 0].astype(float)
    fs = rec.fs

    beats = [
        int(s) for s in ann.sample
    ]
    return signal, fs, np.array(beats, dtype=int)


# =====================================================
# 3) EXTRAER FEATURES PARA UN REGISTRO
# =====================================================

def build_features_for_one_record(rec_id, signal, fs, ann_beats):
    """
    Corre MMDLite, DMACsLite, detectores clásicos y genera features.
    Contiene un fallback si DMACS falla por ventanas cortas.
    """

    # --- MMDLite ---
    peaks_mmd, env_mmd = run_mmdlite(signal, fs)

    # --- DMACsLite (con fallback seguro) ---
    try:
        # versión nueva (3 valores)
        peaks_dmac, env_dmac, sqi_array = run_dmacslite(signal, fs)

    except Exception:
        print(f"⚠️  DMACS falló en {rec_id}, usando fallback seguro (env=0, sqi=1)")
        try:
            # versión vieja (2 valores)
            peaks_dmac, env_dmac = run_dmacslite(signal, fs)
            sqi_array = np.ones_like(signal, dtype=float)
        except Exception:
            # fallo total → inventamos valores válidos
            peaks_dmac = np.array([], dtype=int)
            env_dmac = np.zeros_like(signal, dtype=float)
            sqi_array = np.ones_like(signal, dtype=float)

    # --- Detectores clásicos ---
    peaks_neurokit  = detect_r_peaks_neurokitlite(signal, fs)
    peaks_gilbert   = detect_r_peaks_gilbertlite(signal, fs)
    peaks_christov  = detect_r_peaks_christovlite(signal, fs)

    # --- Candidatos = unión ---
    candidate_indices = np.unique(np.concatenate([
        peaks_mmd,
        peaks_dmac,
        peaks_neurokit,
        peaks_gilbert,
        peaks_christov
    ]))

    # --- Construcción final del DataFrame ---
    df_rec = build_features_for_record(
        record_id=rec_id,
        fs=fs,
        signal=signal,
        ann_beats=ann_beats,
        candidate_indices=candidate_indices,
        peaks_mmd=peaks_mmd,
        env_mmd=env_mmd,
        peaks_dmac=peaks_dmac,
        env_dmac=env_dmac,
        peaks_neurokit=peaks_neurokit,
        peaks_gilbert=peaks_gilbert,
        peaks_christov=peaks_christov,
        sqi_array=sqi_array,
    )

    return df_rec

def build_dataset_v2():
    all_dfs = []

    # ----- MIT-BIH -----
    print("===== Procesando MIT-BIH =====")
    for rec_id in MITBIH_RECORDS:
        print(f"MITBIH → {rec_id}")
        signal, fs, ann_beats = load_signal_and_ann_mitbih(rec_id)
        df_rec = build_features_for_one_record(rec_id, signal, fs, ann_beats)
        all_dfs.append(df_rec)

    # ----- QTDB -----
    print("===== Procesando QTDB =====")
    for rec_id in QTDB_RECORDS:   # si la lista está vacía, no hace nada
        print(f"QTDB → {rec_id}")
        signal, fs, ann_beats = load_signal_and_ann_qtdb(rec_id)
        df_rec = build_features_for_one_record(rec_id, signal, fs, ann_beats)
        all_dfs.append(df_rec)

    # Concatenar todo
    df_all = pd.concat(all_dfs, ignore_index=True)
    return df_all

# =====================================================
# 5) MAIN
# =====================================================

def main():
    print("Construyendo Erpintos Dataset V2 (MITBIH + QTDB)...")
    df = build_dataset_v2()
    print(f"Total filas: {len(df)}")
    df.to_csv("erpintos_dataset_v2.csv", index=False)
    print("📁 Guardado → erpintos_dataset_v2.csv")


if __name__ == "__main__":
    main()