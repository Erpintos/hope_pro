#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GENERADOR DE CASOS DIFÍCILES (V6)
---------------------------------
Escanea registros completos de los "Partidos Duros"
y genera un CSV con TODAS las ventanas consecutivas (step 2s) y features V6.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

# --- CONFIGURACIÓN ---
THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dea_core.extractor_features_v6 import compute_features_v6, FEATURE_NAMES  # type: ignore

# Ruta de las bases
DB_ROOT = Path("/Users/santiagopintospeleteiro/Documents/Proyecto/hope_pro/data/physionet")

# LOS "PARTIDOS DUROS"
HARD_CASES = [
    # (DB, Record)
    ("MITBIH", "200"),  # Bigeminismo (FP clásico)
    ("MITBIH", "203"),  # Ruido extremo (FP clásico)
    ("MITBIH", "207"),  # FV real (Debe pitar)
    ("MITBIH", "208"),  # Bigeminismo
    ("MITBIH", "106"),  # PVCs
    ("MITBIH", "118"),  # PVCs
    ("VFDB", "420"),    # FV fina / lenta
    ("VFDB", "421"),    # El difícil
    ("VFDB", "424"),    # Rescate por deuda
    ("VFDB", "425"),    # FV intermitente
    ("AFDB", "04015"),  # FA (Debe callar)
]

DB_MAP = {
    "MITBIH": "mitdb",
    "VFDB":   "vfdb",
    "AFDB":   "afdb",
}


def main():
    out_csv = "shock_windows_v6_HARD_CASES.csv"
    fs_target = 250.0
    win_sec = 8.0
    step_sec = 2.0  # solapamiento alto para ver detalle fino

    print(f"🚀 GENERANDO DATASET DE DIAGNÓSTICO: {out_csv}")

    records_data = []

    for db_name, rec_name in HARD_CASES:
        print(f"   -> Procesando {db_name}/{rec_name} ...")

        folder = DB_MAP.get(db_name)
        if folder is None:
            print(f"      ⚠️ DB {db_name} no mapeada en DB_MAP. Saltando.")
            continue

        rec_path = DB_ROOT / folder / rec_name

        if not rec_path.with_suffix(".hea").exists():
            print(f"      ⚠️ No encontrado: {rec_path}.hea")
            continue

        try:
            # Leer registro completo, canal 0
            sig, fields = wfdb.rdsamp(str(rec_path), channels=[0])
            sig = sig[:, 0]
            fs_orig = float(fields["fs"])

            # Resample si hace falta
            if fs_orig != fs_target:
                t_orig = np.arange(len(sig)) / fs_orig
                t_new = np.arange(0, t_orig[-1], 1.0 / fs_target)
                sig = np.interp(t_new, t_orig, sig)

            win_samples = int(win_sec * fs_target)
            step_samples = int(step_sec * fs_target)

            n_windows = 0

            for start in range(0, len(sig) - win_samples, step_samples):
                end = start + win_samples
                segment = sig[start:end]

                feats, names = compute_features_v6(segment, fs_target)

                row = {
                    "db": db_name,
                    "record": rec_name,  # limpio: "200", "421", etc.
                    "start_sec": start / fs_target,
                    "end_sec": end / fs_target,
                    "shock": -1,  # dummy para debug
                }
                for n, v in zip(names, feats):
                    row[n] = float(v)

                records_data.append(row)
                n_windows += 1

            print(f"      ✅ {n_windows} ventanas extraídas.")

        except Exception as e:
            print(f"      ❌ Error en {db_name}/{rec_name}: {e}")

    if records_data:
        df = pd.DataFrame(records_data)
        df.to_csv(out_csv, index=False)
        print(f"\n🎉 CSV Generado: {out_csv} ({len(df)} filas)")
    else:
        print("\n❌ No se generaron datos.")


if __name__ == "__main__":
    main()