#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BUILD_SHOCK_WINDOWS_MULTIBASE_V5
--------------------------------
Crea un NPZ multibase con FEATURES V5 (no las ventanas crudas).

Fuentes:
  - shock_windows_vfdb.csv      (parada, verdad=1)
  - shock_windows_cudb.csv      (parada, verdad=1)
  - shock_windows_mitbih.csv    (vivos, verdad=0)
  - shock_windows_nsrdb.csv     (vivos, verdad=0)
  - shock_windows_fantasia.csv  (vivos, verdad=0)

Estos CSV se asumen como "catálogos" con al menos:
  - columna tipo 'record' (nombre del registro WFDB)
  - columna tipo 'start' o 'start_idx' (muestra inicial de la ventana)
  - opcional: columna 'label' (0/1). Si no está, se usa default_label.

A partir de eso:
  - se lee la señal desde las carpetas: vfdb/, cudb/, mitbih/, nsrdb/, fantasia/
  - se extrae una ventana de 8 s (por defecto) a 250 Hz
  - se calculan las features V5 (shock_features_v5)
  - se guarda un NPZ:

      train/data/shock_windows_multibase_v5.npz

  con:
      X -> matriz (N, n_features)
      y -> vector (N,) con 0=no-shock, 1=shock
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from dea_core.shock_features_v5 import extract_shock_features_v5


def _infer_column(df, candidates):
    """
    Busca la primera columna en df.columns que contenga alguno de los
    patrones en 'candidates' (en minúsculas).
    Lanza ValueError si no encuentra ninguna.
    """
    cols = [c.lower() for c in df.columns]
    for pat in candidates:
        for c in df.columns:
            if pat in c.lower():
                return c
    raise ValueError(
        f"No se encuentra ninguna columna compatible con {candidates} en {df.columns}"
    )


def load_db_windows(
    csv_path: Path,
    db_dir: Path,
    fs: float = 250.0,
    win_sec: float = 8.0,
    default_label: int = 1,
):
    """
    Lee un CSV de ventanas (shock_windows_XXX.csv), localiza:
      - record
      - start_idx
      - (opcional) label
    y genera:
      X: matriz de features v5
      y: vector de etiquetas 0/1
    cargando las señales WFDB desde db_dir.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encuentra CSV: {csv_path}")

    print(f"📥 Cargando catálogo de ventanas: {csv_path.name}")
    df = pd.read_csv(csv_path)

    # Inferir columnas de forma robusta
    record_col = _infer_column(df, ["record", "rec", "nombre"])
    start_col = _infer_column(df, ["start", "start_idx", "inicio", "idx"])

    # Etiqueta: si no hay columna clara de label, usamos la por defecto
    label_col = None
    for pat in ["label", "shock", "y", "target"]:
        for c in df.columns:
            if pat in c.lower():
                label_col = c
                break
        if label_col is not None:
            break

    win_samp = int(fs * win_sec)

    X_list = []
    y_list = []

    current_rec = None
    current_sig = None

    for _, row in df.iterrows():
        rec_name = str(row[record_col]).strip()
        start_idx = int(row[start_col])

        if label_col is not None:
            label = int(row[label_col])
        else:
            label = int(default_label)

        # Cargar registro WFDB solo cuando cambia
        if current_rec != rec_name:
            rec_path = db_dir / rec_name
            try:
                record = wfdb.rdrecord(str(rec_path))
            except Exception as e:
                print(f"⚠️  No se pudo leer {rec_path}: {e}")
                continue

            # asumimos canal 0 (como en el resto del proyecto)
            current_sig = record.p_signal[:, 0].astype(float)
            current_rec = rec_name

        if current_sig is None:
            continue

        end_idx = start_idx + win_samp
        if end_idx > len(current_sig):
            # Ventana que se sale por el final -> la saltamos
            continue

        segment = current_sig[start_idx:end_idx]

        # Normalización robusta
        max_val = np.max(np.abs(segment))
        if max_val > 1e-6:
            segment = segment / max_val

        # Features V5
        feats = extract_shock_features_v5(segment, fs)
        X_list.append(feats)
        y_list.append(label)

    if not X_list:
        raise RuntimeError(f"No se generaron ventanas válidas desde {csv_path}")

    X = np.vstack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int8)

    print(
        f"   -> {csv_path.name}: {X.shape[0]} ventanas, "
        f"{np.sum(y==1)} SHOCK, {np.sum(y==0)} NO_SHOCK"
    )
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vfdb_csv", type=str, required=True)
    parser.add_argument("--cudb_csv", type=str, required=True)
    parser.add_argument("--mitbih_csv", type=str, required=True)
    parser.add_argument("--nsrdb_csv", type=str, required=True)
    parser.add_argument("--fantasia_csv", type=str, required=True)
    parser.add_argument("--out_npz", type=str, required=True)

    parser.add_argument("--fs", type=float, default=250.0)
    parser.add_argument("--win_sec", type=float, default=8.0)

    args = parser.parse_args()

    fs = float(args.fs)
    win_sec = float(args.win_sec)

    # Directorios WFDB (los tienes en raíz)
    base_dir = Path(".")
    vfdb_dir = base_dir / "vfdb"
    cudb_dir = base_dir / "cudb"
    mitbih_dir = base_dir / "mitbih"
    nsrdb_dir = base_dir / "nsrdb"
    fantasia_dir = base_dir / "fantasia"

    X_all = []
    y_all = []

    # VFDB (parada, label=1)
    X_vfdb, y_vfdb = load_db_windows(
        csv_path=Path(args.vfdb_csv),
        db_dir=vfdb_dir,
        fs=fs,
        win_sec=win_sec,
        default_label=1,
    )
    X_all.append(X_vfdb)
    y_all.append(y_vfdb)

    # CUDB (parada, label=1)
    X_cudb, y_cudb = load_db_windows(
        csv_path=Path(args.cudb_csv),
        db_dir=cudb_dir,
        fs=fs,
        win_sec=win_sec,
        default_label=1,
    )
    X_all.append(X_cudb)
    y_all.append(y_cudb)

    # MITBIH (vivos, label=0)
    X_mitbih, y_mitbih = load_db_windows(
        csv_path=Path(args.mitbih_csv),
        db_dir=mitbih_dir,
        fs=fs,
        win_sec=win_sec,
        default_label=0,
    )
    X_all.append(X_mitbih)
    y_all.append(y_mitbih)

    # NSRDB (vivos, label=0)
    X_nsrdb, y_nsrdb = load_db_windows(
        csv_path=Path(args.nsrdb_csv),
        db_dir=nsrdb_dir,
        fs=fs,
        win_sec=win_sec,
        default_label=0,
    )
    X_all.append(X_nsrdb)
    y_all.append(y_nsrdb)

    # FANTASIA (vivos, label=0)
    X_fant, y_fant = load_db_windows(
        csv_path=Path(args.fantasia_csv),
        db_dir=fantasia_dir,
        fs=fs,
        win_sec=win_sec,
        default_label=0,
    )
    X_all.append(X_fant)
    y_all.append(y_fant)

    X = np.vstack(X_all)
    y = np.concatenate(y_all)

    print("==============================================")
    print(f"Total ventanas: {X.shape[0]}")
    print(f"   Shock     : {np.sum(y==1)}")
    print(f"   No-Shock  : {np.sum(y==0)}")
    print("==============================================")

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, X=X, y=y)
    print("💾 Guardado NPZ:")
    print(f"   {out_npz}")


if __name__ == "__main__":
    main()