#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de extracción de Features V6 (Física + Química + Mates).
Genera el dataset 'shock_windows_v6_global_*.csv' para entrenar el Random Forest.
"""

from __future__ import annotations

import csv
import argparse
import sys
import numpy as np
import wfdb
from pathlib import Path

# ---------------------------------------
# CONFIGURACIÓN DE RUTAS / IMPORTS
# ---------------------------------------

THIS_DIR = Path(__file__).resolve().parent      # .../hope_pro/features
ROOT_DIR = THIS_DIR.parent                      # .../hope_pro
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dea_core.extractor_features_v6 import compute_features_v6, FEATURE_NAMES

# Ruta base donde tienes las bases PhysioNet para V6
DB_ROOT = Path("/Users/santiagopintospeleteiro/Documents/Proyecto/hope_pro/data/physionet")

# Mapa: nombre DB en el CSV -> carpeta real
DB_MAP = {
    "AFDB":   "afdb",
    "LTAFDB": "ltafdb",
    "SDDB":   "sddb",
    "MITBIH": "mitdb",   # por si en el futuro hay MITBIH en el global
    "PTBDB":  "ptbdb",   # cuando la tengas en data/physionet/ptbdb
}

# ---------------------------------------
# FUNCIONES
# ---------------------------------------

def load_ecg_segment(db: str,
                     record: str,
                     start_sec: float,
                     end_sec: float,
                     fs: float) -> np.ndarray:
    """
    Carga un segmento [start_sec, end_sec] de un registro de PhysioNet.
    Usa DB_ROOT + DB_MAP para construir la ruta.
    """
    db_key = db.strip().upper()

    if db_key not in DB_MAP:
        raise ValueError(f"DB desconocida en CSV: '{db_key}'. No está en DB_MAP.")

    db_folder_name = DB_MAP[db_key]

    # Normalizar record:
    #   AFDB,1.0.0/04015  ->  "04015"
    #   PTBDB,1.0.0/patient100/s0399lre -> "s0399lre"
    rec_clean = record.strip()
    if "1.0.0/" in rec_clean:
        rec_clean = rec_clean.split("1.0.0/")[-1]

    rec_name = Path(rec_clean).name
    rec_path = DB_ROOT / db_folder_name / rec_name  # sin extensión

    hea_path = rec_path.with_suffix(".hea")
    if not hea_path.exists():
        raise FileNotFoundError(f"No existe: {hea_path}")

    # Leer canal 0
    sig, _ = wfdb.rdsamp(
        str(rec_path),
        sampfrom=int(start_sec * fs),
        sampto=int(end_sec * fs),
        channels=[0],
    )

    return sig[:, 0].astype(float)


def iter_csv_rows(csv_path: Path):
    """Iterador sobre el CSV global: yield (idx, row_dict)."""
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            yield idx, row


# ---------------------------------------
# MAIN
# ---------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Genera dataset V6 (Física+Química+Mates) en CSV desde shock_windows_new_global.csv"
    )
    parser.add_argument(
        "--csv",
        default="shock_windows_new_global.csv",
        help="CSV de entrada con ventanas globales (db, record, start_sec, end_sec, shock, ...)",
    )
    parser.add_argument(
        "--out",
        default="shock_windows_v6_global.csv",
        help="CSV de salida con features V6.",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=250.0,
        help="Frecuencia de muestreo (Hz).",
    )
    parser.add_argument(
        "--start_row",
        type=int,
        default=0,
        help="Fila inicial (0 = primera fila de datos, sin contar header).",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Máx. nº de filas a procesar en este chunk. None = hasta el final.",
    )
    args = parser.parse_args()

    in_csv = Path(args.csv)
    out_csv = Path(args.out)

    print("🚀 INICIO EXTRACTOR V6")
    print(f"📂 Input:   {in_csv}")
    print(f"📝 Output:  {out_csv}")
    print(f"⚙️  Fs =    {args.fs} Hz")
    print(f"🔢 start_row = {args.start_row}, max_rows = {args.max_rows}")
    print("-" * 50)

    # Nombres de columnas finales
    fieldnames = [
        "db",
        "record",
        "start_sec",
        "end_sec",
        "shock",
    ] + list(FEATURE_NAMES)

    # Si start_row = 0 o el fichero no existe -> lo creamos y escribimos cabecera
    if args.start_row == 0 or not out_csv.exists():
        mode = "w"
        write_header = True
    else:
        mode = "a"
        write_header = False

    total_seen = 0
    total_valid = 0
    total_skipped = 0

    with open(out_csv, mode, newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()
            fout.flush()

        for idx, row in iter_csv_rows(in_csv):
            # Saltar hasta start_row
            if idx < args.start_row:
                continue

            # Respetar max_rows
            if args.max_rows is not None and total_seen >= args.max_rows:
                print(f"🛑 Alcanzado límite de este chunk: {args.max_rows} filas vistas.")
                break

            total_seen += 1

            db = row["db"].strip()
            record = str(row["record"]).strip()
            start_sec = float(row["start_sec"])
            end_sec = float(row["end_sec"])
            shock = int(row["shock"])

            try:
                # 1) Señal cruda
                ecg = load_ecg_segment(db, record, start_sec, end_sec, args.fs)

                # filtro cutre por si viene algo roto
                if ecg.size < int(0.5 * args.fs) or np.std(ecg) < 1e-6:
                    total_skipped += 1
                    continue

                # 2) Features V6
                feats, names = compute_features_v6(ecg, args.fs)

                # 3) Construir fila de salida
                out_row = {
                    "db": db,
                    "record": record,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "shock": shock,
                }
                for n, v in zip(names, feats):
                    out_row[n] = float(v)

                writer.writerow(out_row)
                total_valid += 1

            except Exception as e:
                total_skipped += 1
                if total_skipped <= 10:
                    print(f"⚠️  Fila {idx} saltada ({db}/{record}): {e}")
                elif total_skipped == 11:
                    print("⚠️  (Más errores ocultos para no saturar)")

            # Log cada 1000 filas vistas
            if total_seen % 1000 == 0:
                fout.flush()
                print(
                    f"   → Procesadas: {total_seen:7d}  "
                    f"OK: {total_valid:7d}  SKIP: {total_skipped:7d}"
                )

        fout.flush()

    print("-" * 50)
    print("✅ CHUNK COMPLETADO")
    print(f"   Vistas:   {total_seen}")
    print(f"   Escritas: {total_valid}")
    print(f"   Saltadas: {total_skipped}")


if __name__ == "__main__":
    main()