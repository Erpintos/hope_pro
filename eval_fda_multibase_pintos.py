import numpy as np
import pandas as pd
from pathlib import Path
import joblib


# Tolerancia FDA que queremos (en ms)
TOL_MS = 150


def match_with_tolerance(true_peaks, pred_peaks, fs, tol_ms=TOL_MS):
    tol_samples = int((tol_ms / 1000) * fs)

    true_peaks = np.asarray(true_peaks, dtype=int)
    pred_peaks = np.asarray(pred_peaks, dtype=int)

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


def eval_one_db(name, csv_path, model_path, fs):
    csv_path = Path(csv_path)
    model_path = Path(model_path)

    if not csv_path.exists():
        print(f"[{name}] ❌ CSV no encontrado:", csv_path)
        return None
    if not model_path.exists():
        print(f"[{name}] ❌ Modelo no encontrado:", model_path)
        return None

    print(f"\n=== {name} ===")
    print("CSV:", csv_path)
    print("Modelo:", model_path)
    print("fs:", fs)

    df = pd.read_csv(csv_path)
    if "y" not in df.columns or "idx" not in df.columns:
        print(f"[{name}] ❌ CSV sin columnas 'y' o 'idx'")
        return None

    true_peaks = df.loc[df["y"] == 1, "idx"].values
    idxs = df["idx"].values

    model = joblib.load(model_path)

    # columnas NO usadas como features
    drop_cols = ["y", "record"]
    if "db" in df.columns:
        drop_cols.append("db")
    if "wqrs" in df.columns:
        drop_cols.append("wqrs")
    # por si ya existe una columna 'PINTOS'
    if "PINTOS" in df.columns:
        drop_cols.append("PINTOS")

    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]   # DataFrame, mantiene nombres de columnas
    proba = model.predict_proba(X)[:, 1]

    # Barrido de umbral para F1 con tolerancia ±150 ms
    best = {
        "thr": 0.5,
        "f1": -1.0,
        "precision": 0.0,
        "recall": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }

    for thr in np.linspace(0.1, 0.9, 33):
        pred_peaks = idxs[proba >= thr]
        p, r, f1, tp, fp, fn = match_with_tolerance(true_peaks, pred_peaks, fs, TOL_MS)
        if f1 > best["f1"]:
            best.update({
                "thr": thr,
                "f1": f1,
                "precision": p,
                "recall": r,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            })

    print(f"TOL ±{TOL_MS} ms → "
          f"P={best['precision']:.4f} "
          f"R={best['recall']:.4f} "
          f"F1={best['f1']:.4f} "
          f"TP={best['tp']} FP={best['fp']} FN={best['fn']} "
          f"(thr={best['thr']:.3f})")

    return best


def main():
    # Ajusta paths si algún nombre no coincide con tus CSV/modelos
    databases = [
        {
            "name": "MITBIH",
            "csv": "pintos_mitbih_from_7pro_with_wqrs.csv",
            "model": "pintos_mitbih_rf_from_7pro.joblib",
            "fs": 360.0,
        },
        {
            "name": "INCART",
            "csv": "pintos_incartdb_from_7pro.csv",
            "model": "pintos_incartdb_from_7pro.joblib",
            "fs": 257.0,
        },
        {
            "name": "FANTASIA",
            "csv": "pintos_fantasia_from_7pro.csv",
            "model": "pintos_fantasia_rf_from_7pro.joblib",
            "fs": 250.0,
        },
        {
            "name": "NSRDB",
            "csv": "pintos_nsrdb_from_7pro_with_wqrs.csv",
            "model": "pintos_nsrdb_rf_from_7pro.joblib",
            "fs": 128.0,
        },
        # Cuando tengas NSTDB preparado:
        # {
        #     "name": "NSTDB",
        #     "csv": "pintos_nstdb_from_7pro.csv",
        #     "model": "pintos_nstdb_rf_from_7pro.joblib",
        #     "fs": 360.0,
        # },
    ]

    print("=== EVALUACIÓN MULTIDATABASE PINTOS (FDA ±150 ms) ===")

    results = {}
    for db in databases:
        res = eval_one_db(db["name"], db["csv"], db["model"], db["fs"])
        results[db["name"]] = res

    # Pequeño resumen al final
    print("\n=== RESUMEN F1 POR BASE (PINTOS, ±150 ms) ===")
    for name, res in results.items():
        if res is None:
            print(f"{name:10s}: SKIP")
        else:
            print(f"{name:10s}: F1={res['f1']:.4f} (thr={res['thr']:.3f})")


if __name__ == "__main__":
    main()
