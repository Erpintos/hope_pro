#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import numpy as np
import pandas as pd
import wfdb
from pathlib import Path
import scipy.signal
import multiprocessing as mp
import os

ROOT = Path(__file__).resolve().parents[1]
FS_TARGET = 250.0
WIN_SEC = 8.0
WIN_SAMPLES = int(FS_TARGET * WIN_SEC)

PHYS_DIRS = [
    ROOT / "data" / "physionet",
    Path.home() / "ecg_bases" / "physionet.org" / "files",
    ROOT / "data" / "physionet" / "ptbdb",
]


def find_record(db: str, record: str):
    db = str(db).strip()
    record = str(record).strip()

    # 1) Rutas estándar tipo mitdb/100
    for base in PHYS_DIRS:
        p = base / db / record
        if p.with_suffix(".hea").exists():
            return p.with_suffix("")

    # 2) ptbdb: estructura paciente/subcarpeta/record
    for base in PHYS_DIRS:
        if (base / db).exists():
            for sub in (base / db).rglob("*"):
                if sub.is_file() and sub.suffix == ".hea" and sub.stem == record:
                    return sub.with_suffix("")

    return None


def load_window(db, record, t0, t1):
    path = find_record(db, record)
    if path is None:
        raise FileNotFoundError(f"No encuentro {db}/{record}")

    sig, meta = wfdb.rdsamp(str(path))
    fs_in = float(meta["fs"])
    ch = sig[:, 0].astype(np.float32)

    i0 = int(t0 * fs_in)
    i1 = int(t1 * fs_in)
    if i0 < 0:
        i0 = 0
    if i1 > len(ch):
        i1 = len(ch)

    w = ch[i0:i1]
    if len(w) < 50:
        raise ValueError("Ventana demasiado corta")

    # Resample a 250 Hz
    w250 = scipy.signal.resample(w, WIN_SAMPLES).astype(np.float32)

    # Normalización por ventana
    m = float(np.mean(w250))
    s = float(np.std(w250) + 1e-6)
    w250 = (w250 - m) / s

    return w250.reshape(WIN_SAMPLES, 1).astype(np.float32)


def worker_task(args):
    """
    args = (idx, db, record, t_start, t_end, tipo)
    Devuelve: (idx, ok_flag, window_or_none, tipo, shock)
    """
    idx, db, record, t0, t1, tipo = args
    try:
        w = load_window(db, record, t0, t1)
        tipo = int(tipo)
        shock = 1 if tipo == 3 else 0
        return (idx, 1, w, tipo, shock)
    except Exception:
        return (idx, 0, None, 0, 0)


def main():
    manifest = ROOT / "train" / "cnn_manifest_full.csv"
    out_path = ROOT / "train" / "datasets" / "cnn_full_v7.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest)
    N = len(df)

    print(f"📂 Manifest: {manifest}")
    print(f"🧾 Ventanas totales: {N}")

    X = np.zeros((N, WIN_SAMPLES, 1), dtype=np.float32)
    y_tipo = np.zeros((N,), dtype=np.int8)
    y_shock = np.zeros((N,), dtype=np.int8)

    tasks = []
    for i, row in df.iterrows():
        tasks.append((
            i,
            row["db"],
            row["record"],
            float(row["t_start"]),
            float(row["t_end"]),
            int(row["tipo"]),
        ))

    n_workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"🔥 Lanzando {n_workers} workers en paralelo...")

    ok = 0
    fail = 0
    processed = 0

    with mp.Pool(processes=n_workers) as pool:
        for idx, ok_flag, w, tipo, shock in pool.imap_unordered(worker_task, tasks, chunksize=64):
            processed += 1
            if ok_flag:
                X[idx] = w
                y_tipo[idx] = tipo
                y_shock[idx] = shock
                ok += 1
            else:
                fail += 1

            if processed % 5000 == 0:
                print(f"   · Procesadas {processed}/{N} | OK={ok} | FAIL={fail}")

    print("\n📊 Resumen construcción CNN FULL")
    print(f"   OK   : {ok}")
    print(f"   FAIL : {fail}")

    if ok == 0:
        print("⚠️ Ninguna ventana válida. Revisa rutas PHYS_DIRS y manifest.")
    else:
        np.savez_compressed(out_path, X=X, y_tipo=y_tipo, y_shock=y_shock)
        print(f"\n💾 Dataset CNN FULL guardado en: {out_path}")


if __name__ == "__main__":
    main()