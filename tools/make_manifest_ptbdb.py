#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import csv
from pathlib import Path
import wfdb
import numpy as np

# ------------------------------------------------------
# 1) Path raíz del proyecto
# ------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------
# 2) Directorio PTBDB (ajusta si lo tienes en otro lado)
# ------------------------------------------------------
PTBDB_DIR = ROOT / "data" / "physionet" / "ptbdb"

# ------------------------------------------------------
# 3) Preferencia de derivaciones
# ------------------------------------------------------
LEAD_PRIORITY = [
    "II", "MLII",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

# ------------------------------------------------------
# 4) Mapeo anotaciones → tipo (0–3)
# ------------------------------------------------------
def map_annotation_to_tipo(ann: str) -> int:
    ann = ann.lower()

    # NSR
    if any(x in ann for x in [
        "sinus", "atrial paced", "paced",
        "normal sinus rhythm"
    ]):
        return 0

    # ORG_FAST
    if any(x in ann for x in [
        "atrial fibrillation", "afib",
        "atrial flutter",
        "svt", "supraventricular",
        "junctional", "bundle branch",
        "bbb"
    ]):
        return 1

    # VT
    if any(x in ann for x in [
        "ventricular tachycardia",
        "ventricular flutter",
        "idioventricular",
        "ventricular escape",
        "couplet", "bigeminy", "trigeminy"
    ]):
        return 2

    # FV — PTBDB NO tiene esta clase
    return 3


# ------------------------------------------------------
# 5) Buscar derivación útil
# ------------------------------------------------------
def select_best_lead(record_path: Path):
    rec = wfdb.rdheader(str(record_path))
    available = rec.sig_name

    for lead in LEAD_PRIORITY:
        if lead in available:
            idx = available.index(lead)
            return idx, lead

    return None, None


# ------------------------------------------------------
# 6) Crear ventanas 8s
# ------------------------------------------------------
def generate_windows(record_path: Path, tipo: int):
    idx, lead = select_best_lead(record_path)
    if idx is None:
        return []

    sig, meta = wfdb.rdsamp(str(record_path), channels=[idx])
    fs = float(meta["fs"])
    sig = sig[:, 0].astype(np.float32)

    win_len = int(8 * fs)
    step = win_len  # no solapado (ajustable)

    windows = []
    t_end = len(sig)

    start = 0
    while start + win_len <= t_end:
        end = start + win_len
        windows.append((start / fs, end / fs))
        start += win_len

    return windows


# ------------------------------------------------------
# 7) Main
# ------------------------------------------------------
def main():
    out_csv = ROOT / "train" / "cnn_manifest_ptbdb.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    total_wins = 0

    print("🚀 Generando MANIFEST PTBDB...")

    # Buscar TODOS los .hea en subcarpetas
    hea_files = sorted(PTBDB_DIR.glob("**/*.hea"))
    print(f"   Encontrados {len(hea_files)} episodios")

    for h in hea_files:
        rec_path = h.with_suffix("")
        header = wfdb.rdheader(str(rec_path))

        ann = header.comments[0] if header.comments else "unknown"
        tipo = map_annotation_to_tipo(ann)

        wins = generate_windows(rec_path, tipo)
        total_wins += len(wins)

        for (t0, t1) in wins:
            rows.append((
                "ptbdb",
                rec_path.name,
                float(t0),
                float(t1),
                int(tipo),
            ))

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["db", "record", "t_start", "t_end", "tipo"])
        w.writerows(rows)

    print(f"📄 Guardado: {out_csv}")
    print(f"   Total ventanas: {total_wins}")
    print("✅ PTBDB LISTO")


if __name__ == "__main__":
    main()