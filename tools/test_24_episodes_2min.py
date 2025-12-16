#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_24_episodes_2min.py
------------------------
Test de 2 minutos para los 24 episodios (MITDB + VFDB) con V8.x.

Hace para cada episodio:
  1. Corre 2 minutos con ventanas de 8s (step 2s).
  2. Calcula para cada ventana:
       - p_rf, p_cnn, p_ens
       - score V8
       - qrs_ms
       - decision V8 ("SHOCK_ADVISED" / "NO_SHOCK")
       - label_zone (GREEN/AMBER/GREY_ZONE/RED/VETO)
  3. Guarda un CSV detallado por episodio:
       debug_v8/<db>_<record>_2min_v8.csv
  4. Genera un resumen global:
       debug_v8/episodes_24_2min_summary.csv
     con:
       - nº de ventanas
       - ventanas SHOCK
       - medias p_rf / p_cnn
       - max p_ens
       - avg_score, max_score
       - votos ALTO / GRIS / BAJO
       - decisión global episodio (según reglas sencillas)
"""

from __future__ import annotations
import sys
import csv
import numpy as np
import wfdb
import scipy.signal
from pathlib import Path

# ==================================================
# 1. CONFIGURACIÓN
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dea_core.engine_v7.brain import PintosBrain
    from dea_core.engine_v8.rules_v8 import V8State, v8_step
except ImportError as e:
    print(f"❌ Error importando motor: {e}")
    sys.exit(1)

# Lista de los 24 episodios del test de estrés que ya usamos
# (los mismos que salían en el test_24_episodes_turbo)
EPISODES = [
    ("vfdb", "418", 1),
    ("vfdb", "419", 1),
    ("vfdb", "420", 1),
    ("vfdb", "421", 1),
    ("vfdb", "422", 1),
    ("vfdb", "424", 1),
    ("vfdb", "426", 1),

    ("mitdb", "207", 1),  # episodio shock en MITDB

    # Resto considerados NO_SHOCK en nuestro marco actual
    ("mitdb", "100", 0),
    ("mitdb", "101", 0),
    ("mitdb", "103", 0),
    ("mitdb", "106", 0),
    ("mitdb", "113", 0),
    ("mitdb", "115", 0),
    ("mitdb", "117", 0),
    ("mitdb", "118", 0),
    ("mitdb", "119", 0),
    ("mitdb", "123", 0),
    ("mitdb", "200", 0),
    ("mitdb", "202", 0),
    ("mitdb", "203", 0),
    ("mitdb", "208", 0),
    ("mitdb", "221", 0),
    ("mitdb", "233", 0),
]

DURATION_SEC = 120.0   # 2 minutos
WIN_LEN = 8.0          # ventana 8 s
STEP = 2.0             # paso 2 s

OUT_DIR = ROOT / "debug_v8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = OUT_DIR / "episodes_24_2min_summary.csv"

PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

# ==================================================
# 2. UTILIDADES
# ==================================================

def load_record_segment(db: str, record: str, duration: float):
    """
    Carga el primer 'duration' segundos de un registro de Physionet.
    Devuelve (ecg, fs).
    """
    db = db.strip()
    record = record.strip()
    for base in PHYSIONET_DIRS:
        candidates = [base / db / record, base / db / "1.0.0" / record]
        for path in candidates:
            if path.with_suffix(".hea").exists():
                try:
                    sig, meta = wfdb.rdsamp(str(path), channels=[0])
                    fs = float(meta["fs"])
                    limit = int(duration * fs)
                    return sig[:limit, 0].astype(np.float32), fs
                except Exception:
                    continue
    raise FileNotFoundError(f"No encuentro {db}/{record} en PHYSIONET_DIRS")


def get_qrs_width(sig: np.ndarray, fs: float) -> float:
    """
    Estimador simple de anchura QRS (ms) tipo 'half-peak width'
    sobre señal filtrada 5–20 Hz. Usado como qrs_ms para V8.
    """
    try:
        sos = scipy.signal.butter(2, [5, 20], 'bandpass', fs=fs, output='sos')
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
        width_s = (r - l) / fs
        # factor 1.8 como veníamos haciendo en otros tests
        return float(width_s * 1000.0 * 1.8)
    except Exception:
        return 0.0

# ==================================================
# 3. MAIN
# ==================================================

def main():
    print(f"⏱️  TEST 2 MINUTOS – 24 EPISODIOS (V8.x)")
    print(f"📂 Resultados en: {OUT_DIR}\n")

    rf_path = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
    cnn_path = ROOT / "train" / "models" / "pintos_shock_v7_cnn_full.keras"

    try:
        brain = PintosBrain(rf_path=rf_path, cnn_path=cnn_path, fs=250.0)
    except Exception as e:
        print(f"❌ Error cargando modelos RF/CNN: {e}")
        return

    header = (
        f"{'DB/REC':<12} | {'EXP':<7} | {'WINS':<5} | {'SHOCK_W':<8} | "
        f"{'AVG_SCORE':<9} | {'MAX_SCORE':<9} | {'MEAN_RF':<8} | {'MEAN_CNN':<8} | "
        f"{'MAX_P_ENS':<9} | {'HIGH':<4} | {'GREY':<4} | {'LOW':<4} | {'GLOBAL'}"
    )
    print(header)
    print("-" * len(header))

    summary_rows = []

    for db, rec, exp_shock in EPISODES:
        rec_id = f"{db}/{rec}"
        try:
            ecg, fs = load_record_segment(db, rec, DURATION_SEC)
        except Exception as e:
            print(f"{rec_id:<12} | ERROR CARGA: {e}")
            continue

        win_samples = int(WIN_LEN * fs)
        step_samples = int(STEP * fs)

        windows = []
        times = []
        for i in range(0, len(ecg) - win_samples, step_samples):
            windows.append(ecg[i : i + win_samples])
            times.append(i / fs)

        state = V8State()

        n_wins = len(windows)
        shock_windows = 0
        total_score = 0.0
        max_score = -1e9

        # medias RF/CNN
        sum_rf = 0.0
        sum_cnn = 0.0
        max_p_ens = 0.0

        # votos por ventana según score
        high_votes = 0   # score >= 70
        grey_votes = 0   # 50 <= score < 60
        low_votes = 0    # score < 40

        individual_csv = OUT_DIR / f"{db}_{rec}_2min_v8.csv"
        with individual_csv.open("w", newline="") as f_ind:
            writer = csv.writer(f_ind)
            writer.writerow([
                "t_start",
                "p_rf",
                "p_cnn",
                "p_ens",
                "score",
                "qrs_ms",
                "decision",
                "label_zone",
            ])

            for t_start, win in zip(times, windows):
                try:
                    qrs = get_qrs_width(win, fs)
                    probs = brain.infer_window(win, fs)

                    p_rf = float(probs.get("p_rf", 0.0))
                    p_cnn = float(probs.get("p_cnn", 0.0))
                    p_ens = float(probs.get("p_ens", 0.0))

                    sum_rf += p_rf
                    sum_cnn += p_cnn
                    if p_ens > max_p_ens:
                        max_p_ens = p_ens

                    win_250 = brain._resample_to_fs(win, fs)

                    dec, state, dbg = v8_step(
                        ecg_250=win_250,
                        fs=250.0,
                        probs=probs,
                        state=state,
                        qrs_ms=qrs,
                    )

                    score_val = float(dbg.get("score", 0.0))
                    label_zone = dbg.get("label_zone", "UNK")

                    total_score += score_val
                    if score_val > max_score:
                        max_score = score_val

                    # votos por ventana según score
                    if score_val >= 70.0:
                        high_votes += 1
                    if 50.0 <= score_val < 60.0:
                        grey_votes += 1
                    if score_val < 40.0:
                        low_votes += 1

                    if dec == "SHOCK_ADVISED":
                        shock_windows += 1

                    writer.writerow([
                        f"{t_start:.1f}",
                        f"{p_rf:.3f}",
                        f"{p_cnn:.3f}",
                        f"{p_ens:.3f}",
                        int(round(score_val)),
                        int(round(qrs)),
                        dec,
                        label_zone,
                    ])

                except Exception:
                    # si una ventana rompe algo, la saltamos
                    continue

        if n_wins > 0:
            avg_score = total_score / n_wins
            mean_rf = sum_rf / n_wins
            mean_cnn = sum_cnn / n_wins
        else:
            avg_score = 0.0
            mean_rf = 0.0
            mean_cnn = 0.0
            max_score = 0.0

        # -------------------------------------------
        # DECISIÓN GLOBAL DE EPISODIO (DIRECTOR)
        # -------------------------------------------
        # Regla simple para inspección:
        #  - Si hay ≥ 5 ventanas con SHOCK_ADVISED → SHOCK (Confirmado)
        #  - Si 3-4 ventanas → CHECK (Posible)
        #  - Si 0-2 ventanas pero avg_score alto (>40) → ZONA GRIS (Vigilar)
        #  - Si no → NO_SHOCK

        if shock_windows >= 5:
            global_decision = "SHOCK"
        elif shock_windows >= 3:
            global_decision = "CHECK"
        elif avg_score > 40.0:
            global_decision = "GREY_EP"
        else:
            global_decision = "NO_SHOCK"

        exp_str = "SHOCK" if exp_shock == 1 else "NO_SHOCK"

        print(
            f"{rec_id:<12} | {exp_str:<7} | {n_wins:<5d} | {shock_windows:<8d} | "
            f"{avg_score:<9.1f} | {max_score:<9.1f} | {mean_rf:<8.3f} | {mean_cnn:<8.3f} | "
            f"{max_p_ens:<9.3f} | {high_votes:<4d} | {grey_votes:<4d} | {low_votes:<4d} | {global_decision}"
        )

        summary_rows.append({
            "db": db,
            "record": rec,
            "record_id": rec_id,
            "expected_shock": exp_shock,
            "windows": n_wins,
            "shock_windows": shock_windows,
            "avg_score": avg_score,
            "max_score": max_score,
            "mean_p_rf": mean_rf,
            "mean_p_cnn": mean_cnn,
            "max_p_ens": max_p_ens,
            "high_votes": high_votes,
            "grey_votes": grey_votes,
            "low_votes": low_votes,
            "global_decision": global_decision,
        })

    # Guardar resumen global
    with SUMMARY_PATH.open("w", newline="") as f_sum:
        writer = csv.DictWriter(
            f_sum,
            fieldnames=[
                "db",
                "record",
                "record_id",
                "expected_shock",
                "windows",
                "shock_windows",
                "avg_score",
                "max_score",
                "mean_p_rf",
                "mean_p_cnn",
                "max_p_ens",
                "high_votes",
                "grey_votes",
                "low_votes",
                "global_decision",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n✅ Resumen global guardado en: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()