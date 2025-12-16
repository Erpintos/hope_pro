#!/usr/bin/env python3
"""
Validación de Engine V6 sobre una base completa (MITBIH, NSRDB, VFDB, CUDB, etc.)

Uso típico:

MITBIH (fs=360):
    python3 validate/validate_base_v6.py \
        --db MITBIH \
        --db_path ./mitbih \
        --fs 360 \
        --model_rf train/models/pintos_shock_v6_rf.joblib \
        --model_xgb train/models/pintos_shock_v6_xgb.joblib

VFDB (fs=250):
    python3 validate/validate_base_v6.py \
        --db VFDB \
        --db_path ./vfdb \
        --fs 250 \
        --model_rf train/models/pintos_shock_v6_rf.joblib \
        --model_xgb train/models/pintos_shock_v6_xgb.joblib

Opcional: --pattern para filtrar registros (ej. '2*' o '4??').
"""

from __future__ import annotations

import argparse
import glob
import os

from simulate_engine_v6 import simulate_record


def list_records(db_path: str, pattern: str | None = None) -> list[str]:
    """
    Lista nombres de registros WFDB (sin extensión) en db_path.
    pattern: patrón tipo '2*' para filtrar.
    """
    # Cogemos .dat o .hea
    files_dat = glob.glob(os.path.join(db_path, "*.dat"))
    files_hea = glob.glob(os.path.join(db_path, "*.hea"))
    files = set(files_dat + files_hea)

    records = set()
    for f in files:
        base = os.path.basename(f)
        name = base.split(".")[0]
        records.add(name)

    records = sorted(records)

    if pattern is not None:
        from fnmatch import fnmatch
        records = [r for r in records if fnmatch(r, pattern)]

    return records


def main():
    parser = argparse.ArgumentParser(description="Validar Engine V6 sobre una base.")
    parser.add_argument("--db", type=str, required=True, help="MITBIH, NSRDB, VFDB, CUDB, etc.")
    parser.add_argument("--db_path", type=str, required=True, help="Carpeta de la base WFDB.")
    parser.add_argument("--fs", type=float, required=True, help="Frecuencia de muestreo de la base.")
    parser.add_argument("--model_rf", type=str, required=True, help="Ruta modelo RF V6.")
    parser.add_argument("--model_xgb", type=str, default=None, help="Ruta modelo XGB V6 (opcional).")
    parser.add_argument("--pattern", type=str, default=None, help="Filtro de registros (ej. '2*').")
    parser.add_argument("--win_sec", type=float, default=2.0, help="Ventana (s).")
    parser.add_argument("--step_sec", type=float, default=0.5, help="Paso (s).")
    parser.add_argument("--logs_dir", type=str, default=None, help="Carpeta donde guardar logs por registro (opcional).")

    args = parser.parse_args()

    records = list_records(args.db_path, args.pattern)
    if not records:
        raise FileNotFoundError(f"No se encontraron registros en {args.db_path} con patrón={args.pattern}")

    print("=========================================")
    print(f"🏥 Validando base {args.db} (Engine V6)")
    print("=========================================")
    print(f"Registros: {records}")

    total_recs = 0
    total_windows = 0
    total_shock_windows = 0
    shocked_records = 0

    for r in records:
        total_recs += 1

        out_path = None
        if args.logs_dir is not None:
            out_path = os.path.join(args.logs_dir, f"{args.db.lower()}_{r}.log")

        print(f"  -> Procesando {r} ...")

        summary = simulate_record(
            db=args.db,
            record=r,
            db_path=args.db_path,
            fs_target=args.fs,
            model_rf_path=args.model_rf,
            model_xgb_path=args.model_xgb,
            win_sec=args.win_sec,
            step_sec=args.step_sec,
            out_path=out_path,
        )

        total_windows += summary["total_windows"]
        total_shock_windows += summary["shock_windows"]
        if summary["shock_windows"] > 0:
            shocked_records += 1

        print(
            f"     ventanas={summary['total_windows']}, "
            f"shock_windows={summary['shock_windows']}, "
            f"shock_ratio={summary['shock_ratio']:.3f}, "
            f"first_shock_time={summary['first_shock_time']}"
        )

    print("=========================================")
    print("RESUMEN GLOBAL")
    print("=========================================")
    print(f"Registros analizados   : {total_recs}")
    print(f"Ventanas totales       : {total_windows}")
    print(f"Ventanas SHOCK         : {total_shock_windows}")
    ratio_global = total_shock_windows / total_windows if total_windows > 0 else 0.0
    print(f"Shock ratio global     : {ratio_global:.4f}")
    print(f"Registros con algún SHOCK: {shocked_records} / {total_recs}")


if __name__ == "__main__":
    main()