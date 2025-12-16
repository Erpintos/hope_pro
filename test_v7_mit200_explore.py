#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import argparse

import wfdb
import numpy as np

from dea_core.engine_v7 import PintosSDK


def load_record(rec_name: str, db_dir: str = "mitdb"):
    """
    Carga un registro desde disco si existe, si no desde PhysioNet.
    rec_name: "200", "203", "106", "04015", "418", etc.
    """
    try:
        # Intento ruta local tipo mitdb/200
        record = wfdb.rdsamp(os.path.join(db_dir, rec_name))
    except Exception:
        # Caída a PhysioNet usando nombre de base
        record = wfdb.rdsamp(rec_name, pn_dir=db_dir)

    sig, fields = record
    fs = fields["fs"]
    ecg = sig[:, 0].astype(float)
    return ecg, fs


def run_segment(
    rec_name: str,
    db_dir: str,
    t_start: float,
    t_dur: float,
    win_sec: float = 8.0,
    step_sec: float = 2.0,
    out_dir: str = "debug_v7_explore",
):
    """
    Explora un tramo [t_start, t_start + t_dur] del registro con motor V7.
    Genera CSV: t, p_rf, p_cnn, p_ens, ratio, debt, decision.
    """

    os.makedirs(out_dir, exist_ok=True)

    ecg, fs_in = load_record(rec_name, db_dir=db_dir)
    n = len(ecg)

    print(f"▶ Registro {rec_name} cargado: {n} muestras @ {fs_in} Hz")
    print(f"   Tramo: {t_start:.1f}s → {t_start + t_dur:.1f}s")
    print(f"   Ventana: {win_sec}s, paso: {step_sec}s")

    # SDK híbrido V7
    sdk = PintosSDK(models_dir=None, fs=250.0, debug=False)

    # Índices para cortar
    idx_start = int(t_start * fs_in)
    idx_end = int((t_start + t_dur) * fs_in)
    idx_end = min(idx_end, n)

    if idx_start >= n:
        raise ValueError("t_start fuera del rango del registro.")

    win_len = int(win_sec * fs_in)
    step_len = int(step_sec * fs_in)

    rows = []
    idx = idx_start
    while idx + win_len <= idx_end:
        win = ecg[idx : idx + win_len]
        if win.size == 0:
            idx += step_len
            continue

        t_center = (idx + win_len / 2) / fs_in

        out = sdk.analyze(win, t_now=t_center)

        rows.append(
            {
                "t": round(t_center, 3),
                "p_rf": out.get("p_rf"),
                "p_cnn": out.get("p_cnn"),
                "p_ens": out.get("p_ens"),
                "ratio": out.get("ratio"),
                "debt": out.get("debt"),
                "decision": out.get("decision"),
            }
        )

        idx += step_len

    t_end = t_start + t_dur
    csv_name = f"{db_dir}_{rec_name}_{int(t_start)}s_{int(t_end)}s_v7.csv"
    out_path = os.path.join(out_dir, csv_name)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["t", "p_rf", "p_cnn", "p_ens", "ratio", "debt", "decision"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Guardado: {out_path} ({len(rows)} ventanas)")


def parse_args():
    p = argparse.ArgumentParser(
        description="Exploración del motor V7 sobre un tramo arbitrario del registro."
    )
    p.add_argument("--rec", type=str, required=True, help="Ej: 200, 203, 106, 418...")
    p.add_argument("--db", type=str, default="mitdb", help="Base: mitdb, vfdb, afdb…")
    p.add_argument("--t_start", type=float, default=300.0, help="Inicio (segundos)")
    p.add_argument("--t_dur", type=float, default=240.0, help="Duración (segundos)")
    p.add_argument("--win", type=float, default=8.0, help="Ventana en segundos")
    p.add_argument("--step", type=float, default=2.0, help="Paso en segundos")
    p.add_argument("--out_dir", type=str, default="debug_v7_explore", help="Salida CSV")
    return p.parse_args()


def main():
    args = parse_args()
    run_segment(
        rec_name=args.rec,
        db_dir=args.db,
        t_start=args.t_start,
        t_dur=args.t_dur,
        win_sec=args.win,
        step_sec=args.step,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
