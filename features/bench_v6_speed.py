#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Benchmark del extractor V6 usando el extractor FASTTEST.
NO modifica el extractor original.
"""

from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np

# ---- PATHS / IMPORTS ----

THIS_DIR = Path(__file__).resolve().parent       # .../hope_pro/features
ROOT_DIR = THIS_DIR.parent                       # .../hope_pro

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Usamos el loader REAL del proyecto (NO se toca)
from features.build_shock_features_v6_from_global import load_ecg_segment

# Aquí es donde cambia TODO:
# Importamos el extractor rápido en vez del lento.
from dea_core.extractor_features_v6_FASTTEST import compute_features_v6


def iter_csv_rows(csv_path: Path):
    """Itera sobre el CSV fila a fila (sin cargarlo entero en memoria)."""
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            yield idx, row


def main():
    parser = argparse.ArgumentParser(
        description="Bench de velocidad del extractor FASTTEST (no toca el original)."
    )
    parser.add_argument(
        "--csv",
        default="shock_windows_new_global.csv",
        help="CSV global de ventanas."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=200,
        help="Número de ventanas a medir (mejor 200 que 10k)."
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=250.0,
        help="Frecuencia de muestreo."
    )
    args = parser.parse_args()

    csv_path = (ROOT_DIR / args.csv).resolve()

    print(f"📂 CSV: {csv_path}")
    print(f"🔢 Ventanas a medir: {args.n}")
    print(f"⚙️ Fs: {args.fs} Hz")
    print("-"*50)

    fs = args.fs
    n_target = args.n

    n_done = 0
    n_skipped = 0

    t0 = time.perf_counter()
    t_first = None

    for idx, row in iter_csv_rows(csv_path):
        if n_done >= n_target:
            break

        db = row["db"]
        record = row["record"]
        start_sec = float(row["start_sec"])
        end_sec = float(row["end_sec"])

        try:
            ecg = load_ecg_segment(db, record, start_sec, end_sec, fs)

            if ecg.size < int(0.5*fs) or np.std(ecg) < 1e-6:
                n_skipped += 1
                continue

            if t_first is None:
                t_first = time.perf_counter()

            # *** AQUÍ SE LLAMA AL EXTRACTOR NUEVO ***
            compute_features_v6(ecg, fs)

            n_done += 1

            if n_done % 20 == 0:
                t_now = time.perf_counter()
                elapsed = t_now - t_first
                sec_per_window = elapsed / n_done
                print(f"✅ {n_done}/{n_target} | {sec_per_window:.4f} s/ventana")

        except Exception as e:
            n_skipped += 1
            if n_skipped <= 5:
                print(f"⚠️ Fila {idx} saltada ({db}/{record}): {e}")
            elif n_skipped == 6:
                print("⚠️ Más errores ocultos...")

    t1 = time.perf_counter()
    total_elapsed = t1 - t0

    print("-"*50)
    print(f"🏁 Bench terminado.")
    print(f"   Ventanas VÁLIDAS: {n_done}")
    print(f"   Ventanas saltadas: {n_skipped}")
    print(f"   Tiempo total: {total_elapsed:.1f} s")

    if n_done > 0 and t_first:
        sec_per_window = (t1 - t_first) / n_done
        print(f"⚡ Tiempo medio por ventana: {sec_per_window:.4f} s")


if __name__ == "__main__":
    main()
    