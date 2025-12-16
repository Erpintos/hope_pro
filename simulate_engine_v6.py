#!/usr/bin/env python3
"""
Simulación de PintosDEAEngineV6 sobre un registro WFDB.

- Carga RF (y opcional XGB) entrenados con features_v6.
- Lee un registro ECG (MITBIH, VFDB, etc.).
- Desliza ventanas, calcula p_shock, alimenta EngineV6.
- Guarda log con t, p, ratio, deuda, dec, fsm.

Uso:
    python3 simulate_engine_v6.py \
        --db MITBIH \
        --record 200 \
        --db_path ./mitbih \
        --fs 360 \
        --model_rf train/models/pintos_shock_v6_rf.joblib \
        --model_xgb train/models/pintos_shock_v6_xgb.joblib \
        --win_sec 2.0 \
        --step_sec 0.5 \
        --out logs_v6/mitbih_200.log
"""

from __future__ import annotations

import argparse
import os

import joblib
import numpy as np
import wfdb

from extractor_features_v6 import compute_features_v6
from dea_core.engine_v6 import PintosDEAEngineV6


def load_ecg_record(db_path: str, record_name: str) -> tuple[np.ndarray, float, int]:
    """
    Carga un registro WFDB (monocanal) y devuelve (signal, fs, N).
    """
    rec_path = os.path.join(db_path, record_name)
    record = wfdb.rdrecord(rec_path)
    sig = record.p_signal[:, 0].astype(float)
    fs = float(record.fs)
    N = sig.shape[0]
    return sig, fs, N


def load_models(model_rf_path: str,
                model_xgb_path: str | None = None):
    rf = joblib.load(model_rf_path)
    xgb = None
    if model_xgb_path is not None and os.path.exists(model_xgb_path):
        try:
            xgb = joblib.load(model_xgb_path)
        except Exception as e:
            print(f"⚠️ No se pudo cargar XGB ({e}). Solo se usará RF.")
            xgb = None
    return rf, xgb


def predict_p_for_window(models, window: np.ndarray, fs: float) -> float:
    """
    Calcula p_shock para una ventana usando RF (+ XGB si está).
    """
    rf, xgb = models
    feats, _ = compute_features_v6(window, fs)
    X = feats.reshape(1, -1)

    proba = 0.0
    weight_sum = 0.0

    if rf is not None:
        p_rf = float(rf.predict_proba(X)[0, 1])
        proba += p_rf
        weight_sum += 1.0

    if xgb is not None:
        p_xgb = float(xgb.predict_proba(X)[0, 1])
        proba += p_xgb
        weight_sum += 1.0

    if weight_sum == 0:
        return 0.0

    return proba / weight_sum


def simulate_record(
    db: str,
    record: str,
    db_path: str,
    fs_target: float | None,
    model_rf_path: str,
    model_xgb_path: str | None,
    win_sec: float,
    step_sec: float,
    out_path: str | None = None,
) -> dict:
    """
    Simula EngineV6 sobre un registro y opcionalmente escribe log a fichero.

    Devuelve resumen:
        {
          'total_windows': int,
          'shock_windows': int,
          'shock_ratio': float,
          'first_shock_time': float | None,
        }
    """
    sig, fs_real, N = load_ecg_record(db_path, record)

    # Si se especifica fs_target y difiere, se podría re-muestrear.
    # De momento asumimos que fs_target == fs_real o no se usa.
    fs = fs_target if fs_target is not None else fs_real

    models = load_models(model_rf_path, model_xgb_path)
    engine = PintosDEAEngineV6(fs=fs)

    win_samples = int(win_sec * fs)
    step_samples = int(step_sec * fs)
    if win_samples <= 0 or step_samples <= 0:
        raise ValueError("win_sec y step_sec deben ser > 0")

    rows = []
    total_windows = 0
    shock_windows = 0
    first_shock_time = None

    i = 0
    while i + win_samples <= N:
        window = sig[i : i + win_samples]
        t_center = (i + win_samples / 2.0) / fs

        p = predict_p_for_window(models, window, fs)
        out = engine.step(t_center, p, cpr=0)

        total_windows += 1
        if out["dec"] == "SHOCK_ADVISED":
            shock_windows += 1
            if first_shock_time is None:
                first_shock_time = out["t"]

        rows.append(
            f"{out['t']:.3f}\t{out['p']:.4f}\t{out['ratio']:.4f}\t"
            f"{out['debt']:.4f}\t{out['dec']}\t{out['fsm']}"
        )

        if engine.fsm_state.name == "SHOCK_LOCKED":
            # seguimos registrando o paramos; aquí seguimos por simplicidad
            pass

        i += step_samples

    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            f.write("# t\tp\tratio\tdebt\tdec\tfsm\n")
            for line in rows:
                f.write(line + "\n")
        print(f"💾 Log guardado en: {out_path}")

    shock_ratio = shock_windows / total_windows if total_windows > 0 else 0.0

    return {
        "db": db,
        "record": record,
        "total_windows": total_windows,
        "shock_windows": shock_windows,
        "shock_ratio": shock_ratio,
        "first_shock_time": first_shock_time,
    }


def main():
    parser = argparse.ArgumentParser(description="Simular PintosDEAEngineV6 en un registro.")
    parser.add_argument("--db", type=str, required=True, help="Nombre de base (ej. MITBIH, VFDB)")
    parser.add_argument("--record", type=str, required=True, help="Nombre de registro (ej. 200)")
    parser.add_argument("--db_path", type=str, required=True, help="Ruta a la base (carpeta WFDB)")
    parser.add_argument("--fs", type=float, default=None, help="fs objetivo (si None, usa la del registro)")
    parser.add_argument("--model_rf", type=str, required=True, help="Ruta modelo RF V6")
    parser.add_argument("--model_xgb", type=str, default=None, help="Ruta modelo XGB V6 (opcional)")
    parser.add_argument("--win_sec", type=float, default=2.0, help="Ventana (s)")
    parser.add_argument("--step_sec", type=float, default=0.5, help="Paso (s)")
    parser.add_argument("--out", type=str, default=None, help="Fichero de salida log")

    args = parser.parse_args()

    summary = simulate_record(
        db=args.db,
        record=args.record,
        db_path=args.db_path,
        fs_target=args.fs,
        model_rf_path=args.model_rf,
        model_xgb_path=args.model_xgb,
        win_sec=args.win_sec,
        step_sec=args.step_sec,
        out_path=args.out,
    )

    print("=== RESUMEN ===")
    print(f"{summary['db']} / {summary['record']}")
    print(f"ventanas={summary['total_windows']}, "
          f"shock_windows={summary['shock_windows']}, "
          f"shock_ratio={summary['shock_ratio']:.3f}, "
          f"first_shock_time={summary['first_shock_time']}")


if __name__ == "__main__":
    main()