#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_vfdb_failures_2min.py
--------------------------
Test específico para los 5 casos fallidos de VFDB.
Analiza solo los primeros 120 segundos (2 minutos).

Genera:
 1. Un CSV detallado por cada episodio (ej: vfdb_420_2min_v8.csv)
 2. Un reporte resumen global (vfdb_failures_2min_summary.csv)

Además, aplica el sistema de votos por ventana:

  - VOTO ALTO (SHOCK):     score >= 70
  - VOTO BAJO (NO SHOCK):  score < 40
  - VOTO GRIS (DUDOSO):    50 <= score < 60

Las zonas 40–50 y 60–70 se consideran neutras.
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

# Los 5 pacientes problemáticos
TARGET_RECORDS = ["420", "421", "422", "424", "426"]
DB_NAME = "vfdb"
DURATION_SEC = 120.0

OUT_DIR = ROOT / "debug_v8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = OUT_DIR / "vfdb_failures_2min_summary.csv"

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
    Carga hasta 'duration' segundos del registro (canal 0).
    """
    db = str(db).strip()
    record = str(record).strip()

    for base in PHYSIONET_DIRS:
        candidates = [
            base / db / record,
            base / db / "1.0.0" / record,
        ]
        for path in candidates:
            hea = path.with_suffix(".hea")
            if hea.exists():
                try:
                    sig, meta = wfdb.rdsamp(str(path), channels=[0])
                    fs = float(meta["fs"])
                    limit = int(duration * fs)
                    ecg = sig[:limit, 0].astype(np.float32)
                    return ecg, fs
                except Exception:
                    continue

    raise FileNotFoundError(f"No encuentro {db}/{record} en PHYSIONET_DIRS")


def get_qrs_width(sig: np.ndarray, fs: float) -> float:
    """
    Estimación simple de ancho QRS (ms) usando filtro 5–20 Hz
    y ancho a media amplitud del pico máximo. Reescalado 1.8x.
    """
    try:
        sig = np.asarray(sig, dtype=np.float32).flatten()
        if sig.size < int(0.2 * fs):
            return 0.0

        sos = scipy.signal.butter(2, [5, 20], "bandpass", fs=fs, output="sos")
        filt = scipy.signal.sosfilt(sos, sig)

        margin = int(0.1 * fs)
        if len(filt) <= 2 * margin:
            return 0.0

        peak_idx = int(np.argmax(np.abs(filt[margin:-margin])) + margin)
        peak_val = float(np.abs(filt[peak_idx]))
        if peak_val < 1e-3:
            return 0.0

        half = 0.5 * peak_val
        l = peak_idx
        r = peak_idx

        while l > 0 and np.abs(filt[l]) > half:
            l -= 1
        while r < len(filt) - 1 and np.abs(filt[r]) > half:
            r += 1

        width_sec = (r - l) / float(fs)
        width_ms = width_sec * 1000.0 * 1.8
        return float(width_ms)
    except Exception:
        return 0.0


# ==================================================
# 3. MAIN
# ==================================================
def main() -> None:
    print(f"⏱️  INICIANDO TEST DE 2 MINUTOS ({len(TARGET_RECORDS)} episodios VFDB)...")
    print(f"📂 Guardando resultados en: {OUT_DIR}\n")

    rf_path = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
    cnn_path = ROOT / "train" / "models" / "pintos_shock_v7_cnn_full.keras"

    try:
        brain = PintosBrain(rf_path=rf_path, cnn_path=cnn_path, fs=250.0)
    except Exception as e:
        print(f"❌ Error cargando modelos RF/CNN: {e}")
        return

    summary_rows = []

    header = (
        f"{'CASO':<10} | {'WINS':<4} | {'SHK_w':<6} | "
        f"{'AVG_SCR':<7} | {'MAX_PENS':<9} | "
        f"{'V_ALTO':<6} | {'V_GRIS':<6} | {'V_BAJO':<6} | {'DECISIÓN GLOBAL'}"
    )
    print(header)
    print("-" * len(header))

    for rec in TARGET_RECORDS:
        # ----------------------------
        # CARGA 2 MINUTOS DE ECG
        # ----------------------------
        try:
            ecg, fs_in = load_record_segment(DB_NAME, rec, DURATION_SEC)
        except Exception as e:
            print(f"{rec:<10} | ERROR CARGA: {e}")
            continue

        win_len = 8.0
        step = 2.0
        win_samples = int(win_len * fs_in)
        step_samples = int(step * fs_in)

        windows = []
        times = []

        for i in range(0, len(ecg) - win_samples, step_samples):
            windows.append(ecg[i : i + win_samples])
            times.append(i / fs_in)

        state = V8State()

        shock_count = 0
        total_score = 0.0
        max_pens = 0.0

        # votos por ventana según score
        high_votes = 0  # score >= 70
        low_votes = 0   # score < 40
        grey_votes = 0  # 50 <= score < 60

        individual_csv = OUT_DIR / f"{DB_NAME}_{rec}_2min_v8.csv"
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
                    qrs = get_qrs_width(win, fs_in)
                    probs = brain.infer_window(win, fs_in)

                    p_ens = float(probs.get("p_ens", 0.0))
                    if p_ens > max_pens:
                        max_pens = p_ens

                    win_250 = brain._resample_to_fs(win, fs_in)

                    dec, state, dbg = v8_step(
                        win_250,
                        250.0,
                        probs,
                        state,
                        qrs_ms=float(qrs),
                    )

                    score_val = float(dbg.get("score", 0.0))
                    total_score += score_val

                    # Votos según score
                    if score_val >= 70.0:
                        high_votes += 1
                    elif score_val < 40.0:
                        low_votes += 1
                    elif 50.0 <= score_val < 60.0:
                        grey_votes += 1

                    if dec == "SHOCK_ADVISED":
                        shock_count += 1

                    writer.writerow([
                        f"{t_start:.1f}",
                        f"{float(probs.get('p_rf', 0.0)):.3f}",
                        f"{float(probs.get('p_cnn', 0.0)):.3f}",
                        f"{p_ens:.3f}",
                        int(round(score_val)),
                        int(round(qrs)),
                        dec,
                        dbg.get("label_zone", "UNK"),
                    ])

                except Exception:
                    # Si una ventana falla, seguimos con las demás
                    continue

        n_wins = len(windows)
        avg_score = total_score / n_wins if n_wins > 0 else 0.0

        # ----------------------------
        # LÓGICA GLOBAL (DIRECTOR DEPORTIVO 2 MIN)
        # ----------------------------
        # Usamos votos + shocks por ventana + score medio.
        final_verdict = "NO SHOCK"

        # 1) Muchos votos ALTOS → shock confirmado
        if high_votes >= 5:
            final_verdict = "SHOCK (Votos ALTOS)"

        # 2) Si no llega por votos, pero el motor da muchas ventanas SHOCK
        elif shock_count >= 5:
            final_verdict = "SHOCK (Run V8)"

        # 3) Mezcla de ALTOS+GRISES → caso sospechoso
        elif (high_votes + grey_votes) >= 5 and shock_count >= 1:
            final_verdict = "CHECK (Zona gris)"

        # 4) Sin votos claros pero score medio alto → vigilar
        elif avg_score > 40.0:
            final_verdict = "ZONA GRIS (Vigilar)"

        # 5) Resto → NO SHOCK (no da la cara en 2 minutos)
        else:
            final_verdict = "NO SHOCK"

        print(
            f"{rec:<10} | "
            f"{n_wins:<4} | "
            f"{shock_count:<6} | "
            f"{avg_score:<7.1f} | "
            f"{max_pens:<9.3f} | "
            f"{high_votes:<6} | "
            f"{grey_votes:<6} | "
            f"{low_votes:<6} | "
            f"{final_verdict}"
        )

        summary_rows.append({
            "record": rec,
            "windows": n_wins,
            "shock_windows": shock_count,
            "avg_score": avg_score,
            "max_p_ens": max_pens,
            "high_votes": high_votes,
            "grey_votes": grey_votes,
            "low_votes": low_votes,
            "global_decision": final_verdict,
        })

    # Guardar resumen global
    with SUMMARY_PATH.open("w", newline="") as f_sum:
        writer = csv.DictWriter(
            f_sum,
            fieldnames=[
                "record",
                "windows",
                "shock_windows",
                "avg_score",
                "max_p_ens",
                "high_votes",
                "grey_votes",
                "low_votes",
                "global_decision",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n✅ Análisis detallado guardado en {OUT_DIR}")


if __name__ == "__main__":
    main()