#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXTRACTOR V6 PARALELO - OPTIMIZADO PARA V6 TURBO
-------------------------------------------------
• Mínimo overhead
• Chunks grandes (CPU-friendly)
• Aprovecha 100% tus núcleos
• Compatible con extractor_features_v6 optimizado
"""

from __future__ import annotations
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import wfdb
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# -----------------------
# IMPORTS Y PATHS
# -----------------------
THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dea_core.extractor_features_v6 import compute_features_v6, FEATURE_NAMES

DB_ROOT = Path("/Users/santiagopintospeleteiro/Documents/Proyecto/hope_pro/data/physionet")

DB_MAP = {
    "AFDB": "afdb",
    "LTAFDB": "ltafdb",
    "SDDB": "sddb",
    "MITBIH": "mitdb",
    "VFDB": "vfdb",
    "CUDB": "cudb",
    "NSRDB": "nsrdb",
}

# -----------------------
# 1) FAST LOADER
# -----------------------
def load_ecg_segment_fast(db, record, start, end, fs):
    try:
        folder = DB_MAP.get(db.upper(), db.lower())

        rec_clean = record.replace("1.0.0/", "")
        if "/" in rec_clean:
            rec_clean = rec_clean.split("/")[-1]

        rec_path = DB_ROOT / folder / rec_clean

        if not rec_path.with_suffix(".hea").exists():
            return None

        sig, _ = wfdb.rdsamp(
            str(rec_path),
            sampfrom=int(start * fs),
            sampto=int(end * fs),
            channels=[0],
        )

        return sig[:, 0].astype(float)

    except:
        return None


# -----------------------
# 2) PROCESAMIENTO POR CHUNK
# -----------------------
def process_chunk(df_chunk):
    fs = 250.0
    out = []

    for row in df_chunk.itertuples():
        ecg = load_ecg_segment_fast(row.db, row.record, row.start_sec, row.end_sec, fs)
        if ecg is None:
            continue

        # Señal inválida
        if ecg.size < 100 or np.std(ecg) < 1e-6:
            continue

        try:
            feats, names = compute_features_v6(ecg, fs)

            row_out = {
                "db": row.db,
                "record": row.record,
                "start_sec": row.start_sec,
                "end_sec": row.end_sec,
                "shock": row.shock,
            }

            for k, v in zip(names, feats):
                row_out[k] = float(v)

            out.append(row_out)

        except:
            continue

    return out


# -----------------------
# 3) MAIN
# -----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="shock_windows_new_global.csv")
    parser.add_argument("--out", default="shock_windows_v6_global_FINAL.csv")
    args = parser.parse_args()

    print(f"🚀 Extractor Paralelo V6 Turbo")
    print(f"📂 Leyendo: {args.csv}")

    df = pd.read_csv(args.csv)
    total = len(df)
    print(f"🔢 Ventanas totales: {total}")

    # Chunks grandes → mucho más eficiente
    num_workers = os.cpu_count() - 1
    chunk_count = num_workers * 2       # = 14 chunks en tu Mac
    chunks = np.array_split(df, chunk_count)

    print(f"🔥 Usando {num_workers} procesos")
    print(f"🧩 Chunks generados: {chunk_count}")

    start = time.time()
    all_results = []

    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = list(tqdm(ex.map(process_chunk, chunks), total=len(chunks), unit="chunk"))
        for r in futures:
            all_results.extend(r)

    print(f"\n⏱️ Tiempo total: {(time.time() - start)/60:.1f} min")
    print(f"💾 Guardando {args.out} ({len(all_results)} filas válidas)...")

    pd.DataFrame(all_results).to_csv(args.out, index=False)
    print("🎉 FIN - CSV generado con éxito.")


if __name__ == "__main__":
    main()