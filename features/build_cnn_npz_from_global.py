#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os

import numpy as np
import pandas as pd

# Columnas de metadatos que NO serán usadas como features
META_COLS = {"db", "record", "start_sec", "end_sec", "duration_sec"}
LABEL_COL = "shock"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Construye un NPZ para la CNN a partir de un CSV global "
            "con ventanas y columna 'shock'. "
            "Usa todas las columnas numéricas (excepto meta + etiqueta) como features "
            "y guarda también metadatos (db, record, start_sec, end_sec)."
        )
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="shock_windows_v6_global_FINAL.csv",
        help="CSV global con las ventanas y la columna 'shock'.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="cnn_windows_v6_global.npz",
        help="Ruta de salida del NPZ.",
    )
    args = parser.parse_args()

    csv_path = args.csv
    out_path = args.out

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encuentra el CSV de entrada: {csv_path}")

    print(f"📂 Leyendo CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"🔢 Filas totales: {len(df)}")
    print(f"📊 Columnas: {list(df.columns)}")

    if LABEL_COL not in df.columns:
        raise ValueError(f"El CSV no tiene columna de etiqueta '{LABEL_COL}'.")

    # Filtramos etiquetas válidas 0/1
    df = df[df[LABEL_COL].isin([0, 1])].reset_index(drop=True)
    n_rows = len(df)
    if n_rows == 0:
        raise RuntimeError("No hay filas con etiqueta shock 0/1. Revisa el CSV o el nombre de la columna.")
    print(f"✅ Filas tras filtrar etiquetas 0/1: {n_rows}")

    # --- Seleccionar dinámicamente columnas de features ---
    candidate_cols = [
        c for c in df.columns
        if c not in META_COLS and c != LABEL_COL
    ]

    if not candidate_cols:
        raise RuntimeError(
            "No se han encontrado columnas de features (solo meta + etiqueta). "
            "Asegúrate de que el CSV tiene columnas numéricas de features."
        )

    feature_cols: list[str] = []
    for c in candidate_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            feature_cols.append(c)

    if not feature_cols:
        raise RuntimeError(
            "No hay columnas numéricas de features para la CNN. "
            "Comprueba que el CSV tiene columnas numéricas además de 'shock'."
        )

    print(f"🧠 Usando columnas de features ({len(feature_cols)}):")
    for c in feature_cols:
        print(f"   - {c}")

    # Matrices X (features) e y (labels)
    X = df[feature_cols].to_numpy(dtype=np.float32)   # (N, F)
    y = df[LABEL_COL].to_numpy(dtype=np.int8)         # (N,)

    # Sustituimos NaNs por la media de la columna antes de normalizar
    col_means = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    if inds[0].size > 0:
        print(f"⚠️  Se encontraron NaNs en features. Rellenando con la media de cada columna.")
        X[inds] = np.take(col_means, inds[1])

    # Normalización columna a columna (z-score)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8
    X_norm = (X - mean) / std

    # Forma para CNN 1D: (N, F, 1)
    X_cnn = X_norm[:, :, np.newaxis]

    n = X_cnn.shape[0]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    print(f"📐 Shape final X: {X_cnn.shape} (N, num_features, 1)")
    print(f"📐 y shape: {y.shape}")
    print(f"   Nº de features: {X_cnn.shape[1]}")
    print(f"   Clases: NO_SHOCK={n_neg}, SHOCK={n_pos}")

    # --- Metadatos alineados con las filas ---
    db_meta = df["db"].astype(str).to_numpy()
    record_meta = df["record"].astype(str).to_numpy()
    start_sec_meta = df["start_sec"].astype(np.float32).to_numpy()
    end_sec_meta = df["end_sec"].astype(np.float32).to_numpy()

    print("🧾 Metadatos añadidos al NPZ: db, record, start_sec, end_sec")

    print(f"💾 Guardando NPZ en: {out_path}")
    np.savez_compressed(
        out_path,
        X=X_cnn,
        y=y,
        feature_cols=np.array(feature_cols),
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        db=db_meta,
        record=record_meta,
        start_sec=start_sec_meta,
        end_sec=end_sec_meta,
    )
    print("🎉 NPZ generado correctamente con metadatos.")


if __name__ == "__main__":
    main()