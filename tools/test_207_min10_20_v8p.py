#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import sys
import csv
import numpy as np
import wfdb
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# Ajuste de rutas
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.engine_v8.pintos_brain_v8p import PintosBrainV8P
from dea_core.engine_v8.rules_v8p import V8State, v8_step

OUT_DIR = ROOT / "debug_v8p"
OUT_DIR.mkdir(exist_ok=True, parents=True)

DB = "mitdb"
REC = "207"
FS_TARGET = 250.0

START_MIN = 10          # minuto inicial
END_MIN = 20            # minuto final
WIN_SEC = 8.0           # ventana
STEP_SEC = 8.0          # sin solape


# -------------------------------------------------
# Cargar segmento 10–20 minutos
# -------------------------------------------------
def load_segment(db, rec, fs):
    for base in [
        ROOT / "data" / "physionet",
        Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
        Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
    ]:
        cand = [base / db / rec, base / db / "1.0.0" / rec]
        for p in cand:
            if p.with_suffix(".hea").exists():
                sig, meta = wfdb.rdsamp(str(p), channels=[0])
                fs_real = float(meta["fs"])

                start_samp = int(START_MIN * 60 * fs_real)
                end_samp = int(END_MIN * 60 * fs_real)

                return sig[start_samp:end_samp, 0], fs_real

    raise FileNotFoundError("No encuentro el registro.")


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():

    print(f"⏱ Analizando {REC} (min {START_MIN}–{END_MIN}) con V8P…")

    # Cargar modelo V8P
    brain = PintosBrainV8P(
        rf_path=ROOT / "train/models/pintos_shock_v8p_rf_master.joblib",
        cnn_path=ROOT / "train/models/pintos_shock_v8p_cnn_full.keras",
        fs=FS_TARGET,
    )

    # Cargar ECG
    ecg, fs_real = load_segment(DB, REC, FS_TARGET)
    print(f"  ECG cargado: {len(ecg)} muestras @ {fs_real} Hz")

    # Preparar ventanas
    win_samp = int(WIN_SEC * fs_real)
    step_samp = int(STEP_SEC * fs_real)

    windows = []
    t_starts = []
    for i in range(0, len(ecg) - win_samp, step_samp):
        windows.append(ecg[i:i + win_samp])
        t_starts.append(i / fs_real)

    # Salidas
    csv_path = OUT_DIR / f"{DB}_{REC}_{START_MIN}_{END_MIN}_v8p.csv"
    pdf_path = OUT_DIR / f"{DB}_{REC}_{START_MIN}_{END_MIN}_v8p.pdf"

    state = V8State()

    # ------------------------------------------
    # CSV
    # ------------------------------------------
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t_start", "p_rf", "p_cnn", "p_ens",
            "score", "qrs_ms", "decision", "label_zone"
        ])

        scores = []
        decisions = []

        for t, win in zip(t_starts, windows):
            probs = brain.infer_window(win, fs_real)

            # QRS dummy (como en el test 2min)
            qrs_ms = 0.0

            dec, state, dbg = v8_step(
                brain._resample_to_fs(win, fs_real),
                FS_TARGET,
                probs,
                state,
                qrs_ms
            )

            scores.append(dbg["score"])
            decisions.append(dec)

            w.writerow([
                f"{t:.1f}",
                f"{probs['p_rf']:.3f}",
                f"{probs['p_cnn']:.3f}",
                f"{probs['p_ens']:.3f}",
                f"{dbg['score']:.1f}",
                f"{qrs_ms:.1f}",
                dec,
                dbg["label_zone"]
            ])

    print(f"📄 CSV → {csv_path}")

    # ------------------------------------------
    # PDF gráfico sencillo
    # ------------------------------------------
    plt.figure(figsize=(12, 4))
    plt.plot(scores, label="Score V8P")
    plt.title(f"{REC} — Scores {START_MIN}–{END_MIN} min")
    plt.xlabel("Ventana (8s)")
    plt.ylabel("Score")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(pdf_path)
    plt.close()

    print(f"📄 PDF → {pdf_path}")
    print("✔ Listo.")


if __name__ == "__main__":
    main()