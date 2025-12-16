import argparse
import pandas as pd
import numpy as np

TOLS = [120, 150, 200]  # tolerancia estándar FDA


def match(true_peaks, pred_peaks, tol_samples):
    true_used = np.zeros(len(true_peaks), bool)
    pred_used = np.zeros(len(pred_peaks), bool)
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

    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)

    return prec, rec, f1, tp, fp, fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--det", required=True)
    parser.add_argument("--fs", type=float, default=360)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    true_peaks = df.loc[df["y"] == 1, "idx"].values
    pred_peaks = df.loc[df[args.det] == 1, "idx"].values

    print(f"=== Evaluación FDA QRS para detector: {args.det} ===\n")

    for tol in TOLS:
        tol_samples = int((tol / 1000) * args.fs)
        prec, rec, f1, tp, fp, fn = match(true_peaks, pred_peaks, tol_samples)
        print(f"TOL ±{tol} ms → P={prec:.4f} R={rec:.4f} F1={f1:.4f} TP={tp} FP={fp} FN={fn}")


if __name__ == "__main__":
    main()
