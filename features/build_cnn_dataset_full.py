#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import numpy as np
import pandas as pd
import wfdb
from pathlib import Path
import scipy.signal

ROOT = Path(__file__).resolve().parents[1]
FS_TARGET = 250.0        # CNN siempre en 250Hz
WIN_SEC = 8.0
WIN_SAMPLES = int(FS_TARGET * WIN_SEC)

PHYS_DIRS = [
    ROOT / "data" / "physionet",
    Path.home() / "ecg_bases" / "physionet.org" / "files",
    ROOT / "data" / "physionet" / "ptbdb",
]


def find_record(db: str, record: str):
    for base in PHYS_DIRS:
        p = base / db / record
        if p.with_suffix(".hea").exists():
            return p.with_suffix("")
        # ptbdb tiene estructura distinta
        for sub in (base / db).glob("*/*"):
            if sub.name == record:
                return sub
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
    w = ch[i0:i1]

    if len(w) < 50:
        raise ValueError("Ventana demasiado corta")

    # resample a 250Hz exacto
    new_len = WIN_SAMPLES
    w250 = scipy.signal.resample(w, new_len).astype(np.float32)

    # normalización por ventana
    m = float(np.mean(w250))
    s = float(np.std(w250) + 1e-6)
    w250 = (w250 - m) / s

    return w250.reshape(new_len, 1).astype(np.float32)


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

    ok = 0
    fail = 0

    for i, row in df.iterrows():
        try:
            w = load_window(row["db"], row["record"], row["t_start"], row["t_end"])
            X[i] = w
            y_tipo[i] = int(row["tipo"])
            y_shock[i] = 1 if int(row["tipo"]) == 3 else 0
            ok += 1
        except Exception as e:
            fail += 1
            if fail < 5:
                print(f"⚠️ Error fila {i}: {e}")

        if (i+1) % 5000 == 0:
            print(f"   · Procesadas {i+1}/{N}")

    print(f"\n📊 Resumen")
    print(f"   OK: {ok}")
    print(f"   FAIL: {fail}")

    np.savez_compressed(out_path, X=X, y_tipo=y_tipo, y_shock=y_shock)
    print(f"\n💾 Dataset CNN FULL guardado en: {out_path}")


if __name__ == "__main__":
    main()