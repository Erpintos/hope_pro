#!/usr/bin/env python3
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parent.parent  # .../hope_pro
CSV_MITBIH = ROOT / "shock_windows_mitbih.csv"

RF_PATH = ROOT / "pintos_shock_global_rf.joblib"
XGB_PATH = ROOT / "pintos_shock_global_xgb.joblib"  # puede no existir


HARD_SHOCK = ["100", "102", "104", "105", "106", "107"]
HARD_BORDER = ["200", "205", "207"]


def load_models():
    if not RF_PATH.exists():
        raise FileNotFoundError(f"No se encontró RF en {RF_PATH}")
    rf = joblib.load(RF_PATH)
    print(f"✅ RF cargado: {RF_PATH.name}")

    xgb = None
    if XGB_PATH.exists():
        try:
            xgb = joblib.load(XGB_PATH)
            print(f"✅ XGB cargado: {XGB_PATH.name}")
        except Exception as e:
            print(f"⚠️ No se pudo cargar XGB: {e}")
            xgb = None
    else:
        print("ℹ️ No se encontró modelo XGB, solo se usará RF.")

    return rf, xgb


def load_mitbih_windows():
    if not CSV_MITBIH.exists():
        raise FileNotFoundError(f"No se encontró {CSV_MITBIH}")

    print(f"📂 Cargando {CSV_MITBIH} ...")
    df = pd.read_csv(CSV_MITBIH)

    # columnas que NO son features
    drop_cols = {
        "db",
        "record",
        "start_sec",
        "end_sec",
        "shock",
        "source",
    }
    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("🧱 Features usadas:")
    for c in feature_cols:
        print(f"   - {c}")

    df["record_str"] = df["record"].astype(str)

    return df, feature_cols


def summarize_model_on_record(name, proba, y, thr=0.5):
    """
    Devuelve un dict con métricas básicas para un modelo en un record concreto.
    """
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=int)

    out = {
        "model": name,
        "n_win": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "mean_p_pos": float(proba[y == 1].mean()) if np.any(y == 1) else None,
        "mean_p_neg": float(proba[y == 0].mean()) if np.any(y == 0) else None,
        "any_win_ge_thr": bool((proba >= thr).any()),
        "f1_win": None,
    }

    if np.unique(y).size > 1:
        pred = (proba >= thr).astype(int)
        out["f1_win"] = float(f1_score(y, pred))
    return out


def print_summary_for_record(rec, stats_list):
    print(f"\n📊 Record {rec}:")
    for s in stats_list:
        print(f"  [{s['model']}]")
        print(f"    ventanas      = {s['n_win']}")
        print(f"    shock labels  = {s['n_pos']}   no-shock = {s['n_neg']}")
        if s["mean_p_pos"] is not None:
            print(f"    mean p(shock) en SHOCK   = {s['mean_p_pos']:.3f}")
        if s["mean_p_neg"] is not None:
            print(f"    mean p(shock) en NO_SHOCK= {s['mean_p_neg']:.3f}")
        if s["f1_win"] is not None:
            print(f"    F1 ventana (thr=0.5)     = {s['f1_win']:.3f}")
        print(f"    any p>=0.5 (ventanas)    = {s['any_win_ge_thr']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--thr",
        type=float,
        default=0.5,
        help="Umbral para decidir SHOCK a nivel de ventana (default=0.5)",
    )
    args = parser.parse_args()

    df, feature_cols = load_mitbih_windows()
    rf, xgb = load_models()

    all_records = HARD_SHOCK + HARD_BORDER

    for rec in all_records:
        df_rec = df[df["record_str"] == rec]
        if df_rec.empty:
            print(f"\n⚠️ Record {rec} no encontrado en shock_windows_mitbih.csv, se salta.")
            continue

        X = df_rec[feature_cols].to_numpy(dtype=float)
        y = df_rec["shock"].to_numpy(dtype=int)

        stats = []

        # RF
        proba_rf = rf.predict_proba(X)[:, 1]
        stats.append(summarize_model_on_record("RF_GLOBAL", proba_rf, y, thr=args.thr))

        # XGB (si existe)
        if xgb is not None:
            proba_xgb = xgb.predict_proba(X)[:, 1]
            stats.append(
                summarize_model_on_record("XGB_GLOBAL", proba_xgb, y, thr=args.thr)
            )

        print_summary_for_record(rec, stats)

    print("\n✅ Comparativa terminada.")


if __name__ == "__main__":
    main()