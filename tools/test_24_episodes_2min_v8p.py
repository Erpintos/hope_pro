#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import wfdb
import scipy.signal

from dea_core.engine_v8.pintos_brain_v8p import PintosBrainV8P
from dea_core.engine_v8.rules_v8p import V8State, v8_step

# ---------------------------------------
# CONFIG
# ---------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

# 24 episodios que usamos siempre
CASES = [
    ("vfdb", "418", "SHOCK"),
    ("vfdb", "419", "SHOCK"),
    ("vfdb", "420", "SHOCK"),
    ("vfdb", "421", "SHOCK"),
    ("vfdb", "422", "SHOCK"),
    ("vfdb", "424", "SHOCK"),
    ("vfdb", "426", "SHOCK"),
    ("mitdb", "207", "SHOCK"),
    ("mitdb", "100", "NO_SHOCK"),
    ("mitdb", "101", "NO_SHOCK"),
    ("mitdb", "103", "NO_SHOCK"),
    ("mitdb", "106", "NO_SHOCK"),
    ("mitdb", "113", "NO_SHOCK"),
    ("mitdb", "115", "NO_SHOCK"),
    ("mitdb", "117", "NO_SHOCK"),
    ("mitdb", "118", "NO_SHOCK"),
    ("mitdb", "119", "NO_SHOCK"),
    ("mitdb", "123", "NO_SHOCK"),
    ("mitdb", "200", "NO_SHOCK"),
    ("mitdb", "202", "NO_SHOCK"),
    ("mitdb", "203", "NO_SHOCK"),
    ("mitdb", "208", "NO_SHOCK"),
    ("mitdb", "221", "NO_SHOCK"),
    ("mitdb", "233", "NO_SHOCK"),
]

DURATION_SEC = 120.0            # 2 minutos fijos
WIN_SEC = 8.0                   # 8 s por ventana
STEP_SEC = 8.0                  # SIN solape


# ---------------------------------------
# HELPERS
# ---------------------------------------
def load_record_segment(db: str, rec: str, duration: float):
    for base in PHYSIONET_DIRS:
        for p in [base / db / rec, base / db / "1.0.0" / rec]:
            if p.with_suffix(".hea").exists():
                sig, meta = wfdb.rdsamp(str(p), channels=[0])
                fs = float(meta["fs"])
                limit = int(duration * fs)
                return sig[:limit, 0].astype(np.float32), fs
    raise FileNotFoundError(f"No encuentro {db}/{rec}")


def get_qrs_width(sig: np.ndarray, fs: float) -> float:
    try:
        sos = scipy.signal.butter(2, [5, 20], "bandpass", fs=fs, output="sos")
        filt = scipy.signal.sosfilt(sos, sig)
        margin = int(0.1 * fs)
        if len(filt) < 2 * margin:
            return 0.0
        peak_idx = np.argmax(np.abs(filt[margin:-margin])) + margin
        peak_val = np.abs(filt[peak_idx])
        if peak_val < 1e-3:
            return 0.0
        half = 0.5 * peak_val
        l, r = peak_idx, peak_idx
        while l > 0 and np.abs(filt[l]) > half:
            l -= 1
        while r < len(filt) - 1 and np.abs(filt[r]) > half:
            r += 1
        return ((r - l) / fs) * 1000.0 * 1.8
    except Exception:
        return 0.0


# ---------------------------------------
# MAIN
# ---------------------------------------
def main():
    print("\n  TEST 24 EPISODIOS V8P (2 minutos, ventanas 8s sin solape)\n")
    print(f"{'CASE':<10} | {'EXP':<8} | {'RES':<14} | {'WINS':<4} | {'SHOCK_W':<8} | {'AVG_SC':<6} | {'MAX_SC':<6} | {'MAX_QRS':<7}")
    print("-" * 90)

    rf_path = ROOT / "train" / "models" / "pintos_shock_v8p_rf_master.joblib"
    cnn_path = ROOT / "train" / "models" / "pintos_shock_v8p_cnn_full.keras"

    brain = PintosBrainV8P(rf_path=rf_path, cnn_path=cnn_path, fs=250.0)

    for db, rec, exp_label in CASES:
        try:
            ecg, fs = load_record_segment(db, rec, DURATION_SEC)
        except Exception as e:
            print(f"{(db+'/'+rec):<10} | ERROR LOAD: {e}")
            continue

        fs = float(fs)
        win_samples = int(WIN_SEC * fs)
        step_samples = int(STEP_SEC * fs)

        state = V8State()
        shock_windows = 0
        n_windows = 0
        total_score = 0.0
        max_score = -1e9
        max_qrs = 0.0

        # ventanas SIN solape: range(0, ..., step_samples)
        for start in range(0, max(0, len(ecg) - win_samples + 1), step_samples):
            win = ecg[start : start + win_samples]
            if len(win) < win_samples:
                continue

            n_windows += 1
            qrs = get_qrs_width(win, fs)
            probs = brain.infer_window(win, fs)

            sig_250 = brain._resample_to_fs(win, fs)
            dec, state, dbg = v8_step(sig_250, 250.0, probs, state, qrs_ms=qrs)

            sc = float(dbg.get("score", 0.0))
            total_score += sc
            if sc > max_score:
                max_score = sc
            if qrs > max_qrs:
                max_qrs = qrs

            if dec == "SHOCK_ADVISED":
                shock_windows += 1

        avg_score = (total_score / n_windows) if n_windows > 0 else 0.0

        # Aggregador de episodio (puedes retocar los umbrales si quieres)
        if shock_windows >= 5:
            res_label = "SHOCK"
        else:
            res_label = "NO_SHOCK"

        verdict = "PASS" if res_label == exp_label else "FAIL"

        print(
            f"{(db+'/'+rec):<10} | "
            f"{exp_label:<8} | "
            f"{(res_label + f' ({shock_windows})'):<14} | "
            f"{n_windows:<4} | "
            f"{shock_windows:<8} | "
            f"{avg_score:6.1f} | "
            f"{max_score:6.1f} | "
            f"{max_qrs:7.1f} | "
            f"{'✅' if verdict=='PASS' else '❌'}"
        )

    print("\nFin test 2 min.\n")


if __name__ == "__main__":
    main()