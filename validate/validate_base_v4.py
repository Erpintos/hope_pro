#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VALIDATE BASE V4
----------------
Aplica el modelo RF v4 + motor PINTOS-DEA (engine_sincnn_v4) a una base:

  - Divide cada registro en ventanas (win_sec, step_sec).
  - Calcula features v4 y prob. de SHOCK (RF).
  - Actualiza el motor ventana a ventana.
  - Guarda, por registro:
      * windows: nº total de ventanas
      * shock_windows: nº de ventanas con window_shock=1
      * shock_ratio: shock_windows / windows
      * final_decision: state["decision"] del motor
        ("SHOCK_ADVISED" / "NO_SHOCK")

Salida JSON:
  validate/reports/base_<DB>_v4.json
"""

from pathlib import Path
import argparse
import json

import numpy as np
import wfdb
import joblib

from dea_core.engine_sincnn_v5 import PintosDEAEngineV5


def get_records_from_folder(db_path: Path, pattern: str | None = None):
    """
    Devuelve la lista de nombres de registro (sin extensión) presentes
    en la carpeta db_path. Usa archivos .dat como referencia.
    Si pattern no es None, filtra por prefijo simple.
    """
    recs = []
    for dat_file in sorted(db_path.glob("*.dat")):
        name = dat_file.stem
        if pattern is not None and not name.startswith(pattern):
            continue
        recs.append(name)
    return recs


def validate_base_v4(
    db: str,
    db_path: Path,
    fs: float,
    shock_model_path: Path,
    pattern: str | None = None,
    win_sec: float = 8.0,
    step_sec: float = 4.0,
):
    print(f"\n=== VALIDANDO BASE {db} ===")
    print(f"  Carpeta: {db_path}")
    print(f"  FS: {fs}")
    print(f"  Modelo RF: {shock_model_path}")
    print(f"  Ventana: {win_sec}s, paso: {step_sec}s\n")

    db_path = db_path.expanduser().resolve()
    shock_model_path = shock_model_path.expanduser().resolve()

    if not db_path.exists():
        raise FileNotFoundError(f"No existe la carpeta de base: {db_path}")
    if not shock_model_path.exists():
        raise FileNotFoundError(f"No existe el modelo RF: {shock_model_path}")

    # Cargar modelo RF
    shock_model = joblib.load(str(shock_model_path))

    # Listado de registros
    records = get_records_from_folder(db_path, pattern=pattern)
    print(f"  Registros encontrados: {len(records)}")

    win_samp = int(win_sec * fs)
    step_samp = int(step_sec * fs)

    results_records = []

    for rec_name in records:
        print(f"  -> Procesando {rec_name} ...", flush=True)

        rec_path = db_path / rec_name
        record = wfdb.rdrecord(str(rec_path))
        sig = record.p_signal[:, 0].astype(float)

        # Normalización global básica (opcional)
        max_abs = np.max(np.abs(sig))
        if max_abs > 1e-6:
            sig = sig / max_abs

        engine = PintosDEAEngineV4(
            fs=fs,
            w_rf=1.0,
            w_xgb=0.0,
            w_cnn=0.0,
            p_th=0.40,
            min_consecutive_shock=3,
            min_windows_for_decision=3,
            shock_ratio_th=0.35,
            p_base_debt=0.40,
            min_ratio_debt=0.25,
            thr_debt_avg=0.12,
            history_len=5,
        )

        n_windows = 0
        n_shock_windows = 0

        start = 0
        while start + win_samp <= len(sig):
            end = start + win_samp
            segment = sig[start:end]

            # Features v4
            feats = extract_shock_features_v4(segment, fs)
            feats = np.asarray(feats, dtype=float).reshape(1, -1)

            # Probabilidad RF de SHOCK
            p_rf = float(shock_model.predict_proba(feats)[0, 1])

            state = engine.update(
                segment=segment,
                p_rf=p_rf,
                p_xgb=0.0,
                p_cnn=0.0,
                impedance_ohms=None,
                impedance_trace=None,
                cpr_active=False,
                cpr_rate_cpm=None,
                phase="ANALYSIS",
            )

            n_windows += 1
            if state.get("window_shock", False):
                n_shock_windows += 1

            start += step_samp

        if n_windows > 0:
            shock_ratio = n_shock_windows / float(n_windows)
        else:
            shock_ratio = 0.0

        final_decision = state.get("decision", "NO_DATA")

        results_records.append(
            {
                "record": rec_name,
                "windows": int(n_windows),
                "shock_windows": int(n_shock_windows),
                "shock_ratio": float(shock_ratio),
                "final_decision": final_decision,
            }
        )

    # Construir JSON de salida
    out = {
        "database": db,
        "fs": float(fs),
        "win_sec": float(win_sec),
        "step_sec": float(step_sec),
        "model": str(shock_model_path),
        "n_records": len(results_records),
        "records": results_records,
    }

    out_dir = Path("validate/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"base_{db}_v4.json"

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n💾 Resultados guardados en: {out_path}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        type=str,
        required=True,
        help="Nombre de la base (ej: VFDB, CUDB, MITBIH, EDB, NSRDB, FANTASIA)",
    )
    parser.add_argument(
        "--db_path",
        type=str,
        required=True,
        help="Ruta a la carpeta local de la base",
    )
    parser.add_argument(
        "--fs",
        type=float,
        required=True,
        help="Frecuencia de muestreo (Hz)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default=None,
        help="Patrón opcional para filtrar registros por prefijo",
    )
    parser.add_argument(
        "--win_sec",
        type=float,
        default=8.0,
    )
    parser.add_argument(
        "--step_sec",
        type=float,
        default=4.0,
    )
    parser.add_argument(
        "--shock_model",
        type=str,
        default="train/models/pintos_shock_v4_multibase.joblib",
        help="Ruta al modelo RF v4 multibase",
    )

    args = parser.parse_args()

    validate_base_v4(
        db=args.db,
        db_path=Path(args.db_path),
        fs=args.fs,
        shock_model_path=Path(args.shock_model),
        pattern=args.pattern,
        win_sec=args.win_sec,
        step_sec=args.step_sec,
    )


if __name__ == "__main__":
    main()