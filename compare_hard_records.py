#!/usr/bin/env python3
"""
Comparador RF vs XGB en los Hard Records de MITBIH:

Esperado SHOCK:
    100, 102, 104, 105, 106, 107

Esperado NO_SHOCK:
    200, 205, 207
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import wfdb
from scipy.signal import welch
from scipy.integrate import trapezoid

from dea_core.engine import PintosDEAEngine


HARD_SHOCK = ["100", "102", "104", "105", "106", "107"]
HARD_NO_SHOCK = ["200", "205", "207"]


# ---------------------------------------------------------
# Features: mismas que en train_pintos_shock_global.py
# ---------------------------------------------------------
def extract_shock_features(segment: np.ndarray, fs: float):
    seg = np.asarray(segment, dtype=float)
    n = len(seg)

    # Normalización por máximo (AGC)
    m = np.max(np.abs(seg))
    if m > 0 and np.isfinite(m):
        seg = seg / m

    duration_sec = float(n / fs)
    energy = float(np.mean(seg ** 2))

    # Welch
    f, Pxx = welch(seg, fs=fs, nperseg=min(1024, n))

    def band_pow(bmin, bmax):
        msk = (f >= bmin) & (f <= bmax)
        if not np.any(msk):
            return 0.0
        return float(trapezoid(Pxx[msk], f[msk]))

    total_pow = band_pow(1.0, 30.0)
    if total_pow <= 0:
        total_pow = 1e-9

    vf_band = band_pow(3.0, 9.0)
    vt_band = band_pow(2.0, 4.0)
    low_band = band_pow(1.0, 3.0)
    hf_band = band_pow(10.0, 20.0)

    vf_ratio = vf_band / total_pow
    vt_ratio = vt_band / total_pow
    low_ratio = low_band / total_pow
    hf_ratio = hf_band / total_pow

    return [
        duration_sec,
        energy,
        vf_ratio,
        vt_ratio,
        low_ratio,
        hf_ratio,
    ]


# ---------------------------------------------------------
# Clasifica un registro completo con un modelo + engine
# ---------------------------------------------------------
def run_model_on_record(sig: np.ndarray, fs: float, model, win_sec=8.0, step_sec=2.0):
    win_samp = int(win_sec * fs)
    step_samp = int(step_sec * fs)

    engine = PintosDEAEngine(fs=fs)  # usa los defaults actuales del engine
    start = 0

    total_windows = 0
    shock_windows = 0
    max_p = 0.0
    last_state = None

    while start + win_samp <= len(sig):
        segment = sig[start : start + win_samp]

        feats = extract_shock_features(segment, fs)
        X = np.asarray(feats, dtype=float).reshape(1, -1)

        p = float(model.predict_proba(X)[:, 1])
        max_p = max(max_p, p)

        state = engine.update(
            p_shock=p,
            segment=segment,
            rpeaks=None,
            duration_sec=win_sec,
        )
        last_state = state

        if state["window_decision"] == "SHOCK":
            shock_windows += 1

        total_windows += 1
        start += step_samp

    if last_state is None:
        final_decision = "NO_DATA"
    else:
        final_decision = last_state["decision"]

    return {
        "final": final_decision,
        "shock_windows": shock_windows,
        "total_windows": total_windows,
        "max_p": max_p,
    }


# ---------------------------------------------------------
# Cargar señal WFDB
# ---------------------------------------------------------
def load_record(db_path: Path, rec_id: str):
    rec_path = db_path / rec_id
    sig, info = wfdb.rdsamp(str(rec_path))
    fs = info["fs"]
    lead = sig[:, 0].astype(float)
    return lead, float(fs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", type=str, required=True, help="Ruta a carpeta MITBIH (con .dat)")
    parser.add_argument("--qrs_model", type=str, required=True, help="(No se usa, solo por compatibilidad)")
    parser.add_argument("--rf_model", type=str, required=True, help="Modelo RF global")
    parser.add_argument("--xgb_model", type=str, required=True, help="Modelo XGB global")
    args = parser.parse_args()

    db_path = Path(args.db_path)

    print("🧠 Cargando modelos...")
    # qrs_model se ignora en este script, pero se mantiene el argumento para no romper tus comandos
    _ = joblib.load(args.qrs_model)
    rf = joblib.load(args.rf_model)
    xgb = joblib.load(args.xgb_model)

    print("\n========== HARD RECORDS (ESPERADO SHOCK) ==========")
    for rid in HARD_SHOCK:
        sig, fs = load_record(db_path, rid)

        rf_res = run_model_on_record(sig, fs, rf)
        xgb_res = run_model_on_record(sig, fs, xgb)

        print(f"\nMITBIH/{rid}  (GT = SHOCK)")
        print(f"  RF : final={rf_res['final']}, "
              f"wins={rf_res['shock_windows']}/{rf_res['total_windows']}, "
              f"max_p={rf_res['max_p']:.3f}")
        print(f"  XGB: final={xgb_res['final']}, "
              f"wins={xgb_res['shock_windows']}/{xgb_res['total_windows']}, "
              f"max_p={xgb_res['max_p']:.3f}")

    print("\n========== HARD RECORDS (ESPERADO NO_SHOCK) ==========")
    for rid in HARD_NO_SHOCK:
        sig, fs = load_record(db_path, rid)

        rf_res = run_model_on_record(sig, fs, rf)
        xgb_res = run_model_on_record(sig, fs, xgb)

        print(f"\nMITBIH/{rid}  (GT = NO_SHOCK)")
        print(f"  RF : final={rf_res['final']}, "
              f"wins={rf_res['shock_windows']}/{rf_res['total_windows']}, "
              f"max_p={rf_res['max_p']:.3f}")
        print(f"  XGB: final={xgb_res['final']}, "
              f"wins={rf_res['shock_windows']}/{rf_res['total_windows']}, "
              f"max_p={rf_res['max_p']:.3f}")

    print("\n🏁 Comparativa completada.\n")


if __name__ == "__main__":
    main()
