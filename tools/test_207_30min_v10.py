#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_207_30min_v10.py
---------------------

Analiza 30 minutos de mitdb/207 con el **Core V10**:

- IA híbrida: PintosBrainV10 (RF 28F + CNN v10)
- Cerebro clínico: brain_rules_core_v10 (metrics V10)
- State machine V10: V10State + v10_step (dentro del Core)

Salida:
- CSV: debug_v10/mitdb_207_30min_v10_core.csv
- PDF: debug_v10/mitdb_207_30min_v10_core.pdf
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import wfdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dea_core.engine_v10.pintos_brain_v10 import PintosBrainV10
from dea_core.engine_v10.pintos_core_v10 import PintosCoreV10

# ---------------------------------------------------
# CONFIG GENERAL
# ---------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DB = "mitdb"
REC = "207"
DURATION_SEC = 30 * 60.0      # 30 minutos
WIN_SEC = 8.0                 # ventana 8 s
STEP_SEC = 8.0                # sin solape

OUT_DIR = ROOT / "debug_v10"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUT_DIR / f"{DB}_{REC}_30min_v10_core.csv"
PDF_PATH = OUT_DIR / f"{DB}_{REC}_30min_v10_core.pdf"

# Modelos
RF_PATH = ROOT / "train" / "rf_shock_dataset" / "rf_shock_model_70_30.joblib"
SCALER_PATH = ROOT / "train" / "rf_shock_dataset" / "scaler_rf_shock.joblib"
CNN_PATH = ROOT / "train" / "models" / "pintos_shock_v10_cnn_mix_60_40.keras"

# Dónde buscar las bases de PhysioNet
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]


# ---------------------------------------------------
# UTILIDAD: CARGAR SEGMENTO DE UN REGISTRO
# ---------------------------------------------------
def load_record_segment(db: str, rec: str, duration_sec: float):
    """
    Devuelve (ecg, fs) del canal 0, recortado a 'duration_sec' segundos.
    """
    for base in PHYSIONET_DIRS:
        candidates = [
            base / db / rec,
            base / db / "1.0.0" / rec,
        ]
        for p in candidates:
            hea = p.with_suffix(".hea")
            if hea.exists():
                sig, meta = wfdb.rdsamp(str(p), channels=[0])
                fs = float(meta["fs"])
                limit = int(duration_sec * fs)
                return sig[:limit, 0].astype(np.float32), fs
    raise FileNotFoundError(f"No encuentro {db}/{rec} en {PHYSIONET_DIRS}")


# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
def main():
    print()
    print(f"⏱️  Analizando 30 minutos de {DB}/{REC} con Core V10...")
    print(f"📂 CSV -> {CSV_PATH}")
    print(f"📂 PDF -> {PDF_PATH}")
    print()

    # -----------------------------
    # 1) CEREBRO IA (Brain V10)
    # -----------------------------
    brain = PintosBrainV10(
        rf_path=RF_PATH,
        scaler_path=SCALER_PATH,
        cnn_path=CNN_PATH,
        fs=250.0,
    )

    # -----------------------------
    # 2) CORE V10 (IA + reglas + FSM)
    # -----------------------------
    core = PintosCoreV10(brain=brain)  # usa la ventana interna de 8 s

    # -----------------------------
    # 3) ECG 30 MINUTOS
    # -----------------------------
    ecg, fs = load_record_segment(DB, REC, DURATION_SEC)
    print(f"   fs origen = {fs} Hz, muestras = {len(ecg)}")

    win_samps = int(WIN_SEC * fs)
    step_samps = int(STEP_SEC * fs)

    t_start_list = []
    t_end_list = []
    dec_list = []
    dbg_list = []

    # para las curvas
    p_rf_arr = []
    p_cnn_arr = []
    p_ens_arr = []
    score_comb_arr = []
    t_centers = []

    # -----------------------------
    # 4) LOOP VENTANAS
    # -----------------------------
    for i in range(0, len(ecg) - win_samps + 1, step_samps):
        t_start = i / fs
        t_end = (i + win_samps) / fs
        w = ecg[i : i + win_samps]

        decision, dbg = core.step(
            ecg_segment=w,
            fs_in=fs,
            button_pressed=False,
            pads_ok=True,
        )

        t_start_list.append(t_start)
        t_end_list.append(t_end)
        dec_list.append(decision)
        dbg_list.append(dbg)

        t_centers.append(t_start + WIN_SEC / 2.0)
        p_rf_arr.append(dbg.get("p_rf", np.nan))
        p_cnn_arr.append(dbg.get("p_cnn", np.nan))
        p_ens_arr.append(dbg.get("p_ens", np.nan))
        score_comb_arr.append(dbg.get("score_combined", np.nan))

    n_windows = len(t_start_list)
    print(f"   Ventanas procesadas: {n_windows}")
    print()

    # -----------------------------
    # 5) GUARDAR CSV
    # -----------------------------
    header = [
        "t_start",
        "t_end",
        "p_rf",
        "p_cnn",
        "p_ens",
        "score_rules",
        "score_ia",
        "score_combined",
        "decision_core",
        "state",
        "ui_msg",
        "decision_rules",
        # métricas cerebrales V10
        "df_hz",
        "spec_power_4_10",
        "amp_ptp_mv",
        "instability",
        "sqi",
        "sampen",
        "lpm",
        "sdnn_ms",
        "rpm",
        "coherence_ratio",
        "coherence_incoherent",
    ]

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for t0, t1, dec, dbg in zip(t_start_list, t_end_list, dec_list, dbg_list):
            row = [
                round(t0, 3),
                round(t1, 3),
                dbg.get("p_rf", np.nan),
                dbg.get("p_cnn", np.nan),
                dbg.get("p_ens", np.nan),
                dbg.get("score_rules", np.nan),
                dbg.get("score_ia", np.nan),
                dbg.get("score_combined", np.nan),
                dec,
                dbg.get("state", ""),
                dbg.get("ui_msg", ""),
                dbg.get("decision_rules", ""),
                dbg.get("df_hz", np.nan),
                dbg.get("spec_power_4_10", np.nan),
                dbg.get("amp_ptp_mv", np.nan),
                dbg.get("instability", np.nan),
                dbg.get("sqi", np.nan),
                dbg.get("sampen", np.nan),
                dbg.get("lpm", np.nan),
                dbg.get("sdnn_ms", np.nan),
                dbg.get("rpm", np.nan),
                dbg.get("coherence_ratio", np.nan),
                dbg.get("coherence_incoherent", np.nan),
            ]
            writer.writerow(row)

    print(f"✅ CSV guardado: {CSV_PATH}")

    # -----------------------------
    # 6) PDF: ECG + score + probs
    # -----------------------------
    t_ecg = np.arange(len(ecg)) / fs
    t_centers = np.asarray(t_centers, dtype=float)
    p_rf_arr = np.asarray(p_rf_arr, dtype=float)
    p_cnn_arr = np.asarray(p_cnn_arr, dtype=float)
    p_ens_arr = np.asarray(p_ens_arr, dtype=float)
    score_comb_arr = np.asarray(score_comb_arr, dtype=float)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"{DB}/{REC} - 30 min Core V10")

    # 1) ECG
    ax1 = axes[0]
    ax1.plot(t_ecg, ecg, linewidth=0.4)
    ax1.set_ylabel("ECG (a.u.)")
    ax1.grid(True, linestyle="--", alpha=0.3)

    # sombrear SHOCK
    for t0, dec in zip(t_start_list, dec_list):
        if dec == "SHOCK":
            ax1.axvspan(t0, t0 + WIN_SEC, color="red", alpha=0.15)

    # 2) Score combinado
    ax2 = axes[1]
    ax2.plot(t_centers, score_comb_arr, marker="o", linewidth=1.0)
    ax2.set_ylabel("Score combinado (70/30)")
    ax2.grid(True, linestyle="--", alpha=0.3)

    # 3) Probabilidades IA
    ax3 = axes[2]
    ax3.plot(t_centers, p_rf_arr, marker=".", linewidth=1.0, label="p_rf")
    ax3.plot(t_centers, p_cnn_arr, marker=".", linewidth=1.0, label="p_cnn")
    ax3.plot(t_centers, p_ens_arr, marker=".", linewidth=1.0, label="p_ens")
    ax3.set_ylabel("Prob.")
    ax3.set_xlabel("Tiempo (s)")
    ax3.set_ylim(-0.05, 1.05)
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PDF_PATH)
    plt.close(fig)

    print(f"✅ PDF guardado: {PDF_PATH}")
    print("🏁 Test 207 30min Core V10 completado.")


if __name__ == "__main__":
    main()