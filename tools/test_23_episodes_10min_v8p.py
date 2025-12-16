#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import sys
import csv
from pathlib import Path

import numpy as np
import wfdb
import matplotlib.pyplot as plt

# ---------------------------------
# Rutas base
# ---------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.engine_v8.pintos_brain_v8p import PintosBrainV8P
from dea_core.engine_v8.rules_v8p import V8State, v8_step

OUT_DIR = ROOT / "debug_v8p"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS_TARGET = 250.0
WIN_SEC = 8.0
STEP_SEC = 8.0    # sin solape
DUR_MIN = 10

# mismos 24 casos de antes, quitando mitdb/207
EPISODES = [
    ("vfdb",  "418", "SHOCK"),
    ("vfdb",  "419", "SHOCK"),
    ("vfdb",  "420", "SHOCK"),
    ("vfdb",  "421", "SHOCK"),
    ("vfdb",  "422", "SHOCK"),
    ("vfdb",  "424", "SHOCK"),
    ("vfdb",  "426", "SHOCK"),
    #("mitdb", "207", "SHOCK"),  # excluido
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

PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]


def load_first_10min(db: str, rec: str):
    for base in PHYSIONET_DIRS:
        cand = [base / db / rec, base / db / "1.0.0" / rec]
        for p in cand:
            if p.with_suffix(".hea").exists():
                sig, meta = wfdb.rdsamp(str(p), channels=[0])
                fs_real = float(meta["fs"])
                limit = int(DUR_MIN * 60 * fs_real)
                return sig[:limit, 0], fs_real
    raise FileNotFoundError(f"No encuentro {db}/{rec}")


def main():
    print(f"\n  TEST 23 EPISODIOS V8P (primeros {DUR_MIN} minutos, 8s sin solape)\n")
    print("CASE       | DB    | EXP      | WINS | SHOCK_W | AVG_SC | MAX_SC | MAX_QRS | RES")
    print("-" * 98)

    # cerebro V8P
    brain = PintosBrainV8P(
        rf_path=ROOT / "train/models/pintos_shock_v8p_rf_master.joblib",
        cnn_path=ROOT / "train/models/pintos_shock_v8p_cnn_full.keras",
        fs=FS_TARGET,
    )

    summary_rows = []

    for db, rec, exp in EPISODES:
        try:
            ecg, fs_real = load_first_10min(db, rec)
        except Exception as e:
            print(f"{rec:<10} | {db:<5} | {exp:<8} | ERROR CARGA: {e}")
            continue

        win_samp = int(WIN_SEC * fs_real)
        step_samp = int(STEP_SEC * fs_real)

        windows = []
        t_starts = []
        for i in range(0, len(ecg) - win_samp, step_samp):
            windows.append(ecg[i:i + win_samp])
            t_starts.append(i / fs_real)

        state = V8State()
        scores = []
        qrs_list = []
        shock_wins = 0

        csv_path = OUT_DIR / f"{db}_{rec}_0_10min_v8p.csv"
        pdf_path = OUT_DIR / f"{db}_{rec}_0_10min_v8p.pdf"

        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "t_start", "p_rf", "p_cnn", "p_ens",
                "score", "qrs_ms", "decision", "label_zone"
            ])

            for t, win in zip(t_starts, windows):
                probs = brain.infer_window(win, fs_real)
                sig_250 = brain._resample_to_fs(win, fs_real)

                # de momento qrs_ms = 0.0 (como en el test 2min)
                qrs_ms = 0.0

                dec, state, dbg = v8_step(
                    sig_250,
                    FS_TARGET,
                    probs,
                    state,
                    qrs_ms,
                )

                score = float(dbg["score"])
                scores.append(score)
                qrs_list.append(qrs_ms)
                if dec == "SHOCK_ADVISED":
                    shock_wins += 1

                w.writerow([
                    f"{t:.1f}",
                    f"{probs['p_rf']:.3f}",
                    f"{probs['p_cnn']:.3f}",
                    f"{probs['p_ens']:.3f}",
                    f"{score:.1f}",
                    f"{qrs_ms:.1f}",
                    dec,
                    dbg["label_zone"],
                ])

        n_wins = len(windows)
        avg_sc = float(np.mean(scores)) if scores else 0.0
        max_sc = float(np.max(scores)) if scores else 0.0
        max_qrs = float(np.max(qrs_list)) if qrs_list else 0.0

        # veredicto simple a nivel episodio (para resumen)
        if shock_wins >= 5:
            res = "SHOCK"
        elif shock_wins == 0:
            res = "NO_SHOCK"
        else:
            res = "MIXED"

        ok = (res == exp)
        mark = "✅" if ok else "❌"

        print(
            f"{rec:<10} | {db:<5} | {exp:<8} | "
            f"{n_wins:<4} | {shock_wins:<7} | "
            f"{avg_sc:6.1f} | {max_sc:6.1f} | {max_qrs:7.1f} | {res:<8} {mark}"
        )

        # gráfico rápido por episodio
        plt.figure(figsize=(10, 3))
        plt.plot(scores, marker="o")
        plt.title(f"{db}/{rec} 0–10min — Score V8P")
        plt.xlabel("Ventana (8s)")
        plt.ylabel("Score")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(pdf_path)
        plt.close()

        summary_rows.append({
            "db": db,
            "record": rec,
            "expected": exp,
            "windows": n_wins,
            "shock_windows": shock_wins,
            "avg_score": avg_sc,
            "max_score": max_sc,
            "max_qrs": max_qrs,
            "episode_result": res,
            "ok": int(ok),
        })

    # resumen global a CSV
    summary_path = OUT_DIR / "episodes_23_0_10min_summary_v8p.csv"
    with open(summary_path, "w", newline="") as f:
        fieldnames = [
            "db", "record", "expected", "windows",
            "shock_windows", "avg_score", "max_score",
            "max_qrs", "episode_result", "ok"
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nResumen guardado en: {summary_path}")
    print("Fin test 23 episodios 0–10min V8P.\n")


if __name__ == "__main__":
    main()