#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_24_episodes_v8p.py
-----------------------
Test rápido de 24 episodios (8 SHOCK, 16 NO_SHOCK) con el motor V8P.

Solo imprime un resumen tipo:

CASE        | EXP      | RES      | SCORE | QRS   | VERDICT
-----------------------------------------------------------
vfdb/418    | SHOCK    | SHOCK(9) | 125   | 110   | ✅ PASS
...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import wfdb
import scipy.signal

# =========================
# 1. RUTAS Y IMPORTS MOTOR
# =========================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.engine_v8.pintos_brain_v8p import PintosBrainV8P
from dea_core.engine_v8.rules_v8p import V8State, v8_step

PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

# =========================
# 2. LISTA DE 24 EPISODIOS
# =========================
# Los mismos 24 del test anterior (8 shock, 16 no shock)

EPISODES = [
    # SHOCK (VFDB)
    ("vfdb", "418", True),
    ("vfdb", "419", True),
    ("vfdb", "420", True),
    ("vfdb", "421", True),
    ("vfdb", "422", True),
    ("vfdb", "424", True),
    ("vfdb", "426", True),
    # SHOCK (MITDB)
    ("mitdb", "207", True),

    # NO SHOCK (MITDB duros + sanos)
    ("mitdb", "100", False),
    ("mitdb", "101", False),
    ("mitdb", "103", False),
    ("mitdb", "106", False),
    ("mitdb", "113", False),
    ("mitdb", "115", False),
    ("mitdb", "117", False),
    ("mitdb", "118", False),
    ("mitdb", "119", False),
    ("mitdb", "123", False),
    ("mitdb", "200", False),
    ("mitdb", "202", False),
    ("mitdb", "203", False),
    ("mitdb", "208", False),
    ("mitdb", "221", False),
    ("mitdb", "233", False),
]


# =========================
# 3. UTILIDADES
# =========================

def load_record(db: str, record: str):
    """
    Carga un canal de ECG (lead 0) completo, devuelve (sig, fs).
    """
    for base in PHYSIONET_DIRS:
        candidates = [base / db / record, base / db / "1.0.0" / record]
        for path in candidates:
            hea = path.with_suffix(".hea")
            if hea.exists():
                sig, meta = wfdb.rdsamp(str(path), channels=[0])
                fs = float(meta["fs"])
                return sig[:, 0].astype(np.float32), fs
    raise FileNotFoundError(f"No encuentro {db}/{record}")


def get_qrs_width(sig: np.ndarray, fs: float) -> float:
    """
    Estimador simple de anchura QRS (ms) sobre una ventana.
    Solo para debug/reglas; no hace falta que sea perfecto.
    """
    try:
        sos = scipy.signal.butter(2, [5, 20], "bandpass", fs=fs, output="sos")
        filt = scipy.signal.sosfilt(sos, sig)
        n = len(filt)
        if n < int(0.3 * fs):
            return 0.0

        margin = int(0.1 * fs)
        if n <= 2 * margin:
            return 0.0

        peak_idx = np.argmax(np.abs(filt[margin:-margin])) + margin
        peak_val = abs(float(filt[peak_idx]))
        if peak_val < 1e-3:
            return 0.0

        half = 0.5 * peak_val
        left = peak_idx
        right = peak_idx

        while left > 0 and abs(float(filt[left])) > half:
            left -= 1
        while right < n - 1 and abs(float(filt[right])) > half:
            right += 1

        width_s = (right - left) / fs
        return float(width_s * 1000.0 * 1.8)  # factor de seguridad que ya usabas
    except Exception:
        return 0.0


# =========================
# 4. MAIN
# =========================

def main():
    # --- Cargar modelos V8P ---
    rf_path = ROOT / "train" / "models" / "pintos_shock_v8p_rf_master.joblib"
    cnn_path = ROOT / "train" / "models" / "pintos_shock_v8p_cnn_full.keras"

    brain = PintosBrainV8P(
        rf_path=rf_path,
        cnn_path=cnn_path,
        fs=250.0,
        alpha_rf=0.70,
        alpha_cnn=0.30,
    )

    print("🏎️  TEST 24 EPISODIOS V8P")
    print()
    print(f"{'CASE':<12} | {'EXP':<8} | {'RES':<14} | {'SCORE':<5} | {'QRS':<5} | VERDICT")
    print("-" * 80)

    n_ok = 0
    n_total = 0

    for db, rec, is_shock in EPISODES:
        case_name = f"{db}/{rec}"

        try:
            ecg, fs = load_record(db, rec)
        except Exception as e:
            print(f"{case_name:<12} | ERROR CARGA: {e}")
            continue

        # Ventanas: 8 s, step 2 s
        win_len_s = 8.0
        step_s = 2.0
        win_samples = int(win_len_s * fs)
        step_samples = int(step_s * fs)

        state = V8State()
        shock_windows = 0
        max_score = 0.0
        qrs_list = []

        for start in range(0, len(ecg) - win_samples, step_samples):
            win = ecg[start : start + win_samples]

            # QRS aproximado en fs original
            qrs_ms = get_qrs_width(win, fs)
            qrs_list.append(qrs_ms)

            # Inferencia híbrida
            probs = brain.infer_window(win, fs)
            win_250 = brain._resample_to_fs(win, fs)

            dec, state, dbg = v8_step(
                ecg_250=win_250,
                fs=250.0,
                probs=probs,
                state=state,
                qrs_ms=qrs_ms,
            )

            score_val = float(dbg.get("score", 0.0))
            if score_val > max_score:
                max_score = score_val

            if dec == "SHOCK_ADVISED":
                shock_windows += 1

        # --- Resultado episodio ---
        exp_label = "SHOCK" if is_shock else "NO_SHOCK"
        res_label = "SHOCK" if shock_windows > 0 else "NO_SHOCK"
        res_with_count = f"{res_label} ({shock_windows})"

        mean_qrs = int(round(np.nanmean(qrs_list))) if qrs_list else 0
        max_score_int = int(round(max_score))

        ok = (exp_label == res_label)
        verdict = "✅ PASS" if ok else "❌ FAIL"

        print(
            f"{case_name:<12} | "
            f"{exp_label:<8} | "
            f"{res_with_count:<14} | "
            f"{max_score_int:<5d} | "
            f"{mean_qrs:<5d} | "
            f"{verdict}"
        )

        n_total += 1
        if ok:
            n_ok += 1

    # Resumen final
    if n_total > 0:
        sens_spec_note = (
            "(mezcla SHOCK/NO_SHOCK, mira episodios individualmente para sens/espec)"
        )
        print("\n====================================")
        print(f"✅ EPISODIOS CORRECTOS: {n_ok}/{n_total}")
        print(f"   {sens_spec_note}")
    else:
        print("\n❌ No se ha podido evaluar ningún episodio.")


if __name__ == "__main__":
    main()