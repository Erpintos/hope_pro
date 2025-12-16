#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import csv
from pathlib import Path
import wfdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------
# CONFIG
# ------------------------------------------------------
WIN_SEC = 8.0          # Ventana fija 8s
STEP_SEC = 8.0         # Sin solapado (ajustable)
DBS = [
    ("nsrdb", 0),
    ("fantasia", 0),
    ("qtdb", 1),
    ("cudb", 1),
    ("incartdb", 1),
    ("mitdb", 1),
    ("vfdb", 3),
    ("edb", 3),
]
PTBDB_DIR = ROOT / "data" / "physionet" / "ptbdb"

LEAD_PRIORITY = [
    "II", "MLII",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

# ------------------------------------------------------
# MAPEO DE PTBDB → tipo (0–3)
# ------------------------------------------------------
def map_ptbdb_ann_to_tipo(ann: str) -> int:
    ann = ann.lower()

    # NSR
    if any(k in ann for k in [
        "sinus", "normal sinus", "atrial paced", "paced"
    ]):
        return 0

    # ORG_FAST
    if any(k in ann for k in [
        "atrial fibrillation", "afib",
        "atrial flutter", "svt",
        "supraventricular", "junctional",
        "bundle branch", "bbb"
    ]):
        return 1

    # VT
    if any(k in ann for k in [
        "ventricular tachycardia",
        "idioventricular",
        "ventricular escape",
        "bigeminy", "trigeminy", "couplet"
    ]):
        return 2

    # FV (PTBDB no la tiene)
    return 3


# ------------------------------------------------------
# UTILIDADES
# ------------------------------------------------------
def best_lead(rec_path: Path):
    header = wfdb.rdheader(str(rec_path))
    names = header.sig_name

    for lead in LEAD_PRIORITY:
        if lead in names:
            return names.index(lead)
    return None


def make_windows(record_path: Path, fs: float):
    win = int(WIN_SEC * fs)
    step = int(STEP_SEC * fs)

    siglen = wfdb.rdheader(str(record_path)).sig_len
    out = []
    t = 0

    while t + win <= siglen:
        out.append((t / fs, (t + win) / fs))
        t += step

    return out


# ------------------------------------------------------
# 1) GENERADOR PARA BASES NORMALES
# ------------------------------------------------------
def generate_for_db(db_name: str, tipo_fixed: int):
    base_dir = ROOT / "data" / "physionet" / db_name
    if not base_dir.exists():
        print(f"⚠️ Base NO encontrada: {db_name}")
        return []

    hea_files = sorted(base_dir.glob("**/*.hea"))

    print(f"📂 Leyendo {db_name} → tipo {tipo_fixed} | Registros: {len(hea_files)}")

    rows = []

    for h in hea_files:
        rec_path = h.with_suffix("")
        try:
            fs = float(wfdb.rdheader(str(rec_path)).fs)
        except:
            continue

        wins = make_windows(rec_path, fs)

        for (t0, t1) in wins:
            rows.append((
                db_name,
                rec_path.name,
                float(t0),
                float(t1),
                tipo_fixed,
            ))

    return rows


# ------------------------------------------------------
# 2) GENERADOR ESPECIAL PTBDB
# ------------------------------------------------------
def generate_for_ptbdb():
    if not PTBDB_DIR.exists():
        print("⚠️ PTBDB NO encontrada")
        return []

    print("📂 Leyendo ptbdb → MULTI-TIPO")

    hea_files = sorted(PTBDB_DIR.glob("**/*.hea"))
    rows = []

    for h in hea_files:
        rec_path = h.with_suffix("")
        header = wfdb.rdheader(str(rec_path))

        ann = header.comments[0] if header.comments else "unknown"
        tipo = map_ptbdb_ann_to_tipo(ann)

        idx = best_lead(rec_path)
        if idx is None:
            continue

        try:
            fs = float(header.fs)
        except:
            continue

        wins = make_windows(rec_path, fs)

        for (t0, t1) in wins:
            rows.append((
                "ptbdb",
                rec_path.name,
                float(t0),
                float(t1),
                tipo,
            ))

    return rows


# ------------------------------------------------------
# MAIN
# ------------------------------------------------------
def main():
    out_csv = ROOT / "train" / "cnn_manifest_full.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []

    print("🚀 Generando MANIFEST CNN FULL")

    # Bases normales
    for db_name, tipo_fixed in DBS:
        rows = generate_for_db(db_name, tipo_fixed)
        all_rows.extend(rows)

    # PTBDB
    rows_ptb = generate_for_ptbdb()
    all_rows.extend(rows_ptb)

    # Guardar
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["db", "record", "t_start", "t_end", "tipo"])
        w.writerows(all_rows)

    print(f"✅ MANIFEST FULL guardado en: {out_csv}")
    print(f"   Total ventanas: {len(all_rows)}")


if __name__ == "__main__":
    main()