#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_cnn_shock_windows_v10.py

Crea ventanas RAW de 8s normalizadas (2000 muestras a 250 Hz) etiquetadas como SHOCK (1)
para entrenar la CNN en mezcla 60/40 con NO_SHOCK.

Salida:
    /Volumes/Crucial_X9/Proyecto/hope_pro/train/cnn_shock_windows_v10.npz
    -> X: (N, 2000)
    -> y: (N,)
"""

from pathlib import Path
import numpy as np
import wfdb
import scipy.signal as sps  # <- para remuestrear

DB_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet")
OUT_PATH = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/cnn_shock_windows_v10.npz")

WINDOW_S   = 8.0       # 8 segundos
TARGET_FS  = 250.0     # queremos todas las ventanas a 250 Hz
TARGET_LEN = int(WINDOW_S * TARGET_FS)  # 2000 puntos

rng = np.random.default_rng(42)

# ---------- LISTA DE REGISTROS SHOCK ----------
SHOCK_RECORDS = {
    "mitdb": ["200", "201", "207", "208", "232"],
    "vfdb":  ["418", "419", "420", "421", "422", "423", "424", "425"],
    "cudb":  ["cu01", "cu02", "cu03", "cu34", "cu35"],
}


def get_windows_from_record(db: str, rec_name: str, label: int = 1):
    """
    Extrae ventanas de 8s remuestreadas a 250 Hz (2000 muestras) de un registro.
    Devuelve (X, y) con X shape (n_windows, 2000)
    """
    rec_path = DB_ROOT / db / rec_name
    try:
        record = wfdb.rdrecord(str(rec_path))
    except Exception as e:
        print(f"   ⚠️  Error leyendo {db}/{rec_name}: {e}")
        return None, None

    sig = record.p_signal[:, 0].astype(np.float32)
    fs  = float(getattr(record, "fs", TARGET_FS))

    # --- Remuestrear a 250 Hz si hace falta ---
    if abs(fs - TARGET_FS) > 1e-3:
        # número de muestras nuevas
        n_new = int(len(sig) * (TARGET_FS / fs))
        if n_new < TARGET_LEN:
            print(f"   ⚠️  {db}/{rec_name} tras resample queda corto ({n_new} muestras) -> se salta")
            return None, None
        sig = sps.resample(sig, n_new)
        fs = TARGET_FS

    # --- Ventanas de 8s (2000 puntos) con solape 50% ---
    win_len = TARGET_LEN
    if len(sig) < win_len:
        print(f"   ⚠️  {db}/{rec_name} demasiado corto ({len(sig)} muestras) -> se salta")
        return None, None

    step = win_len // 2
    windows = []
    labels  = []

    for start in range(0, len(sig) - win_len, step):
        w = sig[start:start + win_len].astype(np.float32)

        # normalización ligera (z-score)
        m = float(np.mean(w))
        s = float(np.std(w) + 1e-9)
        w = (w - m) / s

        windows.append(w)
        labels.append(label)

    if not windows:
        return None, None

    X = np.stack(windows)                  # (n_win, 2000)
    y = np.array(labels, dtype=np.int8)    # (n_win,)
    return X, y


if __name__ == "__main__":
    X_list = []
    y_list = []

    print("📦 Construyendo dataset SHOCK 8s para CNN...")

    for db, recs in SHOCK_RECORDS.items():
        for rec in recs:
            print(f"  SHOCK -> {db}/{rec}")
            Xw, yw = get_windows_from_record(db, rec, label=1)
            if Xw is None:
                continue
            X_list.append(Xw)
            y_list.append(yw)

    if not X_list:
        raise RuntimeError("❌ No se ha podido extraer ninguna ventana SHOCK.")

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    print("\n✅ DATASET SHOCK creado")
    print("   X:", X.shape)   # (N, 2000)
    print("   y:", y.shape)
    print("   SHOCK (label=1):", int(np.sum(y == 1)))

    np.savez_compressed(OUT_PATH, X=X, y=y)
    print(f"\n💾 Guardado en: {OUT_PATH}")