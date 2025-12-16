#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd

META_COLS = {"db", "record", "start_sec", "end_sec", "duration_sec"}
LABEL_COL = "shock"

def main():
    parser = argparse.ArgumentParser(
        description="Crea el NPZ para CNN desde shock_windows_v6_global.csv"
    )
    parser.add_argument("--csv", default="shock_windows_v6_global.csv")
    parser.add_argument("--out", default="cnn_windows_v6_global.npz")
    args = parser.parse_args()

    csv_path = args.csv
    out_path = args.out

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No existe CSV: {csv_path}")

    print(f"📂 Leyendo: {csv_path}")
    df = pd.read_csv(csv_path)

    if LABEL_COL not in df:
        raise ValueError("No se encuentra columna 'shock' en el CSV.")

    df = df[df[LABEL_COL].isin([0, 1])].reset_index(drop=True)

    # columnas numéricas excepto meta
    feature_cols = [c for c in df.columns if c not in META_COLS and c != LABEL_COL]
    feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]

    if not feature_cols:
        raise RuntimeError("No hay columnas numéricas de features.")

    print(f"🧠 Features utilizadas ({len(feature_cols)}):")
    for c in feature_cols:
        print(f"   - {c}")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[LABEL_COL].to_numpy(dtype=np.int8)

    # NaN → media
    means = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(means, inds[1])

    # Normalización
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8

    X_norm = (X - mean) / std
    X_cnn = X_norm[:, :, np.newaxis]

    print(f"📏 X shape: {X_cnn.shape}")
    print(f"Clases → 0: {(y==0).sum()}   1: {(y==1).sum()}")

    print(f"💾 Guardando en: {out_path}")
    np.savez_compressed(
        out_path,
        X=X_cnn,
        y=y,
        feature_cols=np.array(feature_cols),
        mean=mean.astype(np.float32),
        std=std.astype(np.float32)
    )
    print("🎉 NPZ generado correctamente.")


if __name__ == "__main__":
    main()