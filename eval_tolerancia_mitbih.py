import pandas as pd
import numpy as np
from pathlib import Path
import argparse


TOL_MS = 150  # tolerancia mundial estándar


def match_with_tolerance(true_peaks, pred_peaks, fs, tol_ms=TOL_MS):
    tol_samples = int((tol_ms / 1000) * fs)

    true_used = np.zeros(len(true_peaks), dtype=bool)
    pred_used = np.zeros(len(pred_peaks), dtype=bool)

    tp = 0

    for i, t in enumerate(true_peaks):
        for j, p in enumerate(pred_peaks):
            if pred_used[j]:
                continue
            if abs(p - t) <= tol_samples:
                tp += 1
                true_used[i] = True
                pred_used[j] = True
                break

    fp = (~pred_used).sum()
    fn = (~true_used).sum()

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return precision, recall, f1, tp, fp, fn


def main():
    parser = argparse.ArgumentParser(description="Evaluación clínica con tolerancia mínima ±150ms")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--fs", type=float, default=360, help="Frecuencia del MITBIH")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    true_peaks = df.loc[df["y"] == 1, "idx"].values

    DETECTORS = [
        "neurokit", "hamilton", "pantom", "christov",
        "elgendi", "engzee", "gqrs", "wqrs"
    ]

    print("=== Evaluación mundial con tolerancia ±150ms ===\n")

    for det in DETECTORS:
        if det not in df.columns:
            continue

        pred_peaks = df.loc[df[det] == 1, "idx"].values

        prec, rec, f1, tp, fp, fn = match_with_tolerance(
            true_peaks, pred_peaks, fs=args.fs, tol_ms=TOL_MS
        )

        print(f"{det:10s}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}   TP={tp}  FP={fp}  FN={fn}")


if __name__ == "__main__":
    main()