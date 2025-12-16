#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VALIDATE_BASE_V5
----------------
Valida una base (VFDB, CUDB, MITBIH, EDB, NSRDB, FANTASIA) usando:

  - RandomForest SHOCK V5 (probabilidad p_shock por ventana)
  - Ventanas deslizantes sobre WFDB
  - Regla por paciente basada en shock_ratio:
        shock_ratio = (# ventanas con p >= p_th) / (# ventanas totales)

Salida:
  - JSON validate/reports/base_<DB>_v5.json con:
      {
        "db": <DB>,
        "fs": fs,
        "p_th": p_th,
        "records": [
          {
            "record": "xxx",
            "n_windows": N,
            "n_shock_windows": K,
            "shock_ratio": K/N
          },
          ...
        ]
      }
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import wfdb

from dea_core.shock_features_v5 import extract_shock_features_v5


def sliding_windows(sig, fs, win_sec=8.0, step_sec=4.0):
    """Generador de ventanas deslizantes."""
    fs = float(fs)
    win_samp = int(win_sec * fs)
    step_samp = int(step_sec * fs)

    start = 0
    N = len(sig)
    while start + win_samp <= N:
        end = start + win_samp
        yield start, end, sig[start:end]
        start += step_samp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, required=True, help="Nombre base (ej. VFDB)")
    parser.add_argument("--db_path", type=str, required=True, help="Ruta a la base WFDB")
    parser.add_argument("--fs", type=float, required=True, help="Frecuencia de muestreo")
    parser.add_argument("--pattern", type=str, default="*")
    parser.add_argument(
        "--shock_model",
        type=str,
        default="train/models/pintos_shock_v5_multibase.joblib",
    )
    parser.add_argument("--win_sec", type=float, default=8.0)
    parser.add_argument("--step_sec", type=float, default=4.0)
    parser.add_argument(
        "--p_th",
        type=float,
        default=0.50,
        help="Umbral de probabilidad para contar una ventana como SHOCK",
    )

    args = parser.parse_args()

    db_name = args.db.upper()
    db_path = Path(args.db_path)
    fs = float(args.fs)
    p_th = float(args.p_th)

    if not db_path.exists():
        raise FileNotFoundError(f"No existe db_path: {db_path}")

    model_path = Path(args.shock_model)
    if not model_path.exists():
        raise FileNotFoundError(f"No se encuentra modelo SHOCK V5: {model_path}")

    print(f"🧠 Cargando modelo SHOCK V5: {model_path}")
    clf = joblib.load(model_path)

    # Buscar registros WFDB (.dat / .hea)
    record_names = sorted(
        {p.stem for p in db_path.glob(args.pattern) if p.suffix in [".dat", ".hea"]}
    )
    if not record_names:
        raise RuntimeError(
            f"No se encontraron registros WFDB en {db_path} con patrón {args.pattern}"
        )

    print(f"📂 Base {db_name} en {db_path}, registros encontrados: {len(record_names)}")

    records_out = []

    reports_dir = Path("validate/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    for rec_name in record_names:
        print(f"  -> Procesando {rec_name} ...")
        record_path = db_path / rec_name
        # wfdb usa el path base (sin sufijo)
        record = wfdb.rdrecord(str(record_path))
        # Usamos primer canal
        sig = record.p_signal[:, 0].astype(float)

        n_windows = 0
        n_shock_windows = 0

        for start, end, segment in sliding_windows(
            sig, fs=fs, win_sec=args.win_sec, step_sec=args.step_sec
        ):
            n_windows += 1
            feats = extract_shock_features_v5(segment, fs=fs).reshape(1, -1)
            p = float(clf.predict_proba(feats)[0, 1])
            if p >= p_th:
                n_shock_windows += 1

        if n_windows == 0:
            shock_ratio = 0.0
        else:
            shock_ratio = n_shock_windows / float(n_windows)

        records_out.append(
            {
                "record": rec_name,
                "n_windows": int(n_windows),
                "n_shock_windows": int(n_shock_windows),
                "shock_ratio": float(shock_ratio),
            }
        )

        print(
            f"     ventanas={n_windows}, shock_windows={n_shock_windows}, "
            f"ratio={shock_ratio:.3f}"
        )

    out = {
        "db": db_name,
        "fs": fs,
        "win_sec": float(args.win_sec),
        "step_sec": float(args.step_sec),
        "p_th": p_th,
        "shock_model": str(model_path),
        "records": records_out,
    }

    out_path = reports_dir / f"base_{db_name}_v5.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n💾 Guardado JSON de base {db_name} en:")
    print(f"   {out_path}")


if __name__ == "__main__":
    main()
