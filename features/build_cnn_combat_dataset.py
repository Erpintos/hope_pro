#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_cnn_combat_dataset.py
---------------------------
Construye el dataset para la CNN COMBAT V7 a partir de ventanas etiquetadas
(manifest CSV).

- Entrada:
    train/cnn_combat_manifest.csv

- Salida:
    train/datasets/cnn_combat_v7.npz

Contiene:
    X_raw:   (N, 2000, 1)  ECG crudo normalizado (8 s @ 250 Hz)
    y_shock: (N,)          0 / 1
    y_tipo:  (N,)          0=NSR, 1=ORG_FAST, 2=VT, 3=FV
    meta:    dict con mapping de clases
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import wfdb
import scipy.signal as sg

# ---------------------------------------------------------------------
# ROOT del proyecto
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Directorios donde buscar las bases WFDB
PHYSIONET_DIRS = [
    # Ruta clásica dentro del proyecto
    ROOT / "data" / "physionet",

    # Ruta externa principal donde descargaste MITDB/EDB/etc.
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),

    # Ruta externa donde descargaste TODAS las bases completas
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),

    # Ruta raíz del proyecto (por si metiste ahí bases sueltas)
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro"),
]

# Mapping de tipos a índices
TIPO_MAP = {
    "NSR": 0,
    "ORG_FAST": 1,
    "VT": 2,
    "FV": 3,
}


def _find_record_path(db: str, record: str) -> Path | None:
    """
    Busca el .hea del registro en las posibles rutas.
    """
    db = str(db).lower().strip()
    record = str(record).strip()

    candidates: list[Path] = []
    for base in PHYSIONET_DIRS:
        candidates.append(base / db / record)
        candidates.append(base / db / "1.0.0" / record)

    for c in candidates:
        if c.with_suffix(".hea").exists():
            return c

    return None


def _load_segment(db: str, record: str, start_sec: float, end_sec: float, fs_target: float = 250.0) -> np.ndarray:
    """
    Carga un segmento de ECG (un solo canal) y lo re-muestrea a fs_target.
    Devuelve un vector 1D de longitud approx. (end_sec - start_sec) * fs_target.
    """
    path = _find_record_path(db, record)
    if path is None:
        raise FileNotFoundError(f"No encuentro registro {db}/{record} en PHYSIONET_DIRS.")

    sig, meta = wfdb.rdsamp(str(path), channels=[0])
    fs_in = float(meta["fs"])
    sig = sig[:, 0].astype(np.float32)
    total_len = len(sig)

    i1 = int(start_sec * fs_in)
    i2 = int(end_sec * fs_in)

    if i1 < 0:
        i1 = 0
    if i2 > total_len:
        i2 = total_len
    if i2 <= i1:
        raise ValueError(f"Ventana vacía: {db}/{record} {start_sec}-{end_sec}s")

    seg = sig[i1:i2]

    # Re-muestrear a fs_target
    dur = end_sec - start_sec
    target_len = int(round(dur * fs_target))
    if target_len <= 0:
        raise ValueError("target_len <= 0")

    seg_resamp = sg.resample(seg, target_len).astype(np.float32)

    # Normalizar (media 0, std 1)
    m = float(np.mean(seg_resamp))
    s = float(np.std(seg_resamp) + 1e-9)
    seg_norm = (seg_resamp - m) / s

    return seg_norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="train/cnn_combat_manifest.csv",
        help="Ruta al CSV de ventanas COMBAT (relativa a la raíz del proyecto).",
    )
    parser.add_argument(
        "--out",
        default="train/datasets/cnn_combat_v7.npz",
        help="Ruta de salida del .npz (relativa a la raíz del proyecto).",
    )
    args = parser.parse_args()

    manifest_path = (ROOT / args.manifest).resolve()
    out_path = (ROOT / args.out).resolve()

    print(f"📂 Manifest: {manifest_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"No existe manifest: {manifest_path}")

    df = pd.read_csv(manifest_path)

    required_cols = ["db", "record", "start_sec", "end_sec", "shock_bin", "tipo"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Falta columna '{c}' en el manifest.")

    X_list: list[np.ndarray] = []
    y_shock_list: list[int] = []
    y_tipo_list: list[int] = []

    n_total = len(df)
    print(f"🧾 Ventanas en manifest: {n_total}")

    for idx, row in df.iterrows():
        db = str(row["db"])
        record = str(row["record"])
        start_sec = float(row["start_sec"])
        end_sec = float(row["end_sec"])
        shock_bin = int(row["shock_bin"])
        tipo_str = str(row["tipo"]).strip().upper()

        if tipo_str not in TIPO_MAP:
            print(f"⚠️ Tipo desconocido '{tipo_str}' en fila {idx}, salto.")
            continue
        tipo_idx = TIPO_MAP[tipo_str]

        try:
            seg = _load_segment(db, record, start_sec, end_sec, fs_target=250.0)
            # Queremos SIEMPRE 8 s (2000 muestras). Si no, ajustamos.
            target_len = int(8.0 * 250.0)
            if len(seg) != target_len:
                seg = sg.resample(seg, target_len).astype(np.float32)

            X_list.append(seg.astype(np.float32))
            y_shock_list.append(shock_bin)
            y_tipo_list.append(tipo_idx)

        except Exception as e:
            print(f"⚠️ Error en fila {idx} ({db}/{record} {start_sec}-{end_sec}s): {e}")
            continue

        if (idx + 1) % 10 == 0 or (idx + 1) == n_total:
            print(f"   · Procesadas {idx+1}/{n_total} ventanas.")

    if not X_list:
        raise RuntimeError("No se ha podido construir ninguna ventana válida para la CNN.")

    X = np.stack(X_list, axis=0)  # shape (N, 2000)
    y_shock = np.array(y_shock_list, dtype=np.int8)
    y_tipo = np.array(y_tipo_list, dtype=np.int8)

    # Añadir dimensión de canal para Conv1D: (N, 2000, 1)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    print("\n📊 Resumen dataset CNN COMBAT")
    print(f"   X shape      : {X.shape}")
    print(f"   y_shock shape: {y_shock.shape}")
    print(f"   y_tipo shape : {y_tipo.shape}")
    print("   Clases tipo  :")
    inv_map = {v: k for k, v in TIPO_MAP.items()}
    for k in sorted(inv_map.keys()):
        n_k = int((y_tipo == k).sum())
        print(f"      {k} -> {inv_map[k]} : {n_k} ventanas")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "tipo_map": TIPO_MAP,
        "fs": 250.0,
        "window_sec": 8.0,
    }

    np.savez_compressed(
        out_path,
        X=X,
        y_shock=y_shock,
        y_tipo=y_tipo,
        meta=meta,
    )

    print(f"\n✅ Dataset CNN COMBAT guardado en: {out_path}")


if __name__ == "__main__":
    main()