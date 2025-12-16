#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_207_10min_v8p.py
---------------------
Analiza 10 minutos de mitdb/207 con V8P:
- Ventanas 8s sin solape
- CSV con RF/CNN/Score/decisión
- PDF con ECG + Score + p_rf/p_cnn
"""

from __future__ import annotations
import sys
import csv
from pathlib import Path

import numpy as np
import wfdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------
# RUTAS / IMPORTS
# ----------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.engine_v8.pintos_brain_v8p import PintosBrainV8P
from dea_core.engine_v8.rules_v8p import V8State, v8_step

# ----------------------------------------
# CONFIG
# ----------------------------------------
DB = "mitdb"
REC = "207"
DURATION_SEC = 600.0   # 10 minutos
WIN_SEC = 8.0          # ventana 8s
STEP_SEC = 8.0         # sin solape

OUT_DIR = ROOT / "debug_v8p"
OUT_DIR.mkdir(exist_ok=True, parents=True)
CSV_PATH = OUT_DIR / f"{DB}_{REC}_10min_v8p.csv"
PDF_PATH = OUT_DIR / f"{DB}_{REC}_10min_v8p.pdf"

PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

# ----------------------------------------
# UTILIDADES
# ----------------------------------------
def load_record_segment(db: str, rec: str, duration: float):
    for base in PHYSIONET_DIRS:
        candidates = [base / db / rec, base / db / "1.0.0" / rec]
        for path in candidates:
            if path.with_suffix(".hea").exists():
                sig, meta = wfdb.rdsamp(str(path), channels=[0])
                fs = float(meta["fs"])
                limit = int(duration * fs)
                return sig[:limit, 0].astype(np.float32), fs
    raise FileNotFoundError(f"No encuentro {db}/{rec} en {PHYSIONET_DIRS}")


# ----------------------------------------
# MAIN
# ----------------------------------------
def main():
    print(f"⏱️  Analizando 10 minutos de {DB}/{REC} con V8P...")
    print(f"📂 CSV -> {CSV_PATH}")
    print(f"📂 PDF -> {PDF_PATH}")

    # Cerebro híbrido V8P
    brain = PintosBrainV8P(
        rf_path=ROOT / "train/models/pintos_shock_v8p_rf_master.joblib",
        cnn_path=ROOT / "train/models/pintos_shock_v8p_cnn_full.keras",
        fs=250.0,
    )

    # ECG bruto 10 min
    ecg, fs = load_record_segment(DB, REC, DURATION_SEC)

    win_samps = int(WIN_SEC * fs)
    step_samps = int(STEP_SEC * fs)

    windows = []
    t_start_list = []
    for i in range(0, len(ecg) - win_samps, step_samps):
        windows.append(ecg[i : i + win_samps])
        t_start_list.append(i / fs)

    state = V8State()

    # Para plots
    t_centers = []
    scores = []
    p_rf_list = []
    p_cnn_list = []
    p_ens_list = []
    decisions = []

    # ----------------------------------------
    # CSV DETALLADO
    # ----------------------------------------
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "t_start",
                "p_rf",
                "p_cnn",
                "p_ens",
                "score",
                "qrs_ms",
                "decision",
                "label_zone",
            ]
        )

        for t_start, win in zip(t_start_list, windows):
            # Probs híbridas
            probs = brain.infer_window(win, fs)
            # Remuestreo a 250 para V8P
            win_250 = brain._resample_to_fs(win, fs)

            # --- Paso V8P ---
            dec, state, dbg = v8_step(
                ecg_250=win_250,
                fs=250.0,
                probs=probs,
                state=state,
            )

            score = float(dbg["score"])
            qrs_ms = float(dbg.get("qrs_ms", 0.0))
            label_zone = dbg.get("label_zone", "UNK")

            writer.writerow(
                [
                    f"{t_start:.1f}",
                    f"{probs['p_rf']:.3f}",
                    f"{probs['p_cnn']:.3f}",
                    f"{probs['p_ens']:.3f}",
                    f"{score:.1f}",
                    f"{qrs_ms:.1f}",
                    dec,
                    label_zone,
                ]
            )

            # Para gráficos
            t_centers.append(t_start + WIN_SEC / 2.0)
            scores.append(score)
            p_rf_list.append(probs["p_rf"])
            p_cnn_list.append(probs["p_cnn"])
            p_ens_list.append(probs["p_ens"])
            decisions.append(dec)

    # ----------------------------------------
    # PLOTS -> PDF
    # ----------------------------------------
    t_ecg = np.arange(len(ecg)) / fs
    scores = np.array(scores, dtype=float)
    p_rf_arr = np.array(p_rf_list, dtype=float)
    p_cnn_arr = np.array(p_cnn_list, dtype=float)
    p_ens_arr = np.array(p_ens_list, dtype=float)
    t_centers = np.array(t_centers, dtype=float)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"{DB}/{REC} - 10 min V8P")

    # 1) ECG
    ax1 = axes[0]
    ax1.plot(t_ecg, ecg, linewidth=0.4)
    ax1.set_ylabel("ECG (a.u.)")
    ax1.grid(True, linestyle="--", alpha=0.3)

    # Sombrear ventanas SHOCK
    for t0, dec in zip(t_start_list, decisions):
        if dec == "SHOCK_ADVISED":
            ax1.axvspan(t0, t0 + WIN_SEC, color="red", alpha=0.15)

    # 2) SCORE
    ax2 = axes[1]
    ax2.plot(t_centers, scores, marker="o", linewidth=1.0)
    ax2.axhline(55.0, linestyle="--", alpha=0.5)
    ax2.axhline(60.0, linestyle="--", alpha=0.7)
    ax2.set_ylabel("Score V8P")
    ax2.grid(True, linestyle="--", alpha=0.3)

    # 3) p_rf / p_cnn / p_ens
    ax3 = axes[2]
    ax3.plot(t_centers, p_rf_arr, marker=".", linewidth=1.0, label="p_rf")
    ax3.plot(t_centers, p_cnn_arr, marker=".", linewidth=1.0, label="p_cnn")
    ax3.plot(t_centers, p_ens_arr, marker=".", linewidth=1.0, label="p_ens")
    ax3.set_ylabel("Prob.")
    ax3.set_xlabel("Tiempo (s)")
    ax3.set_ylim(-0.05, 1.05)
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PDF_PATH)
    plt.close(fig)

    print("✅ Hecho.")


if __name__ == "__main__":
    main()