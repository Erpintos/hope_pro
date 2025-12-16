#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_cnn_noshock_hard_v8.py
----------------------------
Construye un dataset de ventanas NO_SHOCK "duras" para reeducar la CNN.

- Episodios casi-shock, feos, aberrantes, isquémicos, TWA, etc.
- Todo etiquetado como NO_SHOCK (0) para el guardian NO_SHOCK.

Salida:
    /Volumes/Crucial_X9/Proyecto/hope_pro/train/cnn_noshock_hard_windows_v8.npz
        X: (N, 2000)
        y: (N,)
        db: (N,)
        rec: (N,)
"""

import numpy as np
import wfdb
from wfdb import processing
from pathlib import Path

# -------------------------
# Paths
# -------------------------
DB_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet")
OUT_PATH = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/cnn_noshock_hard_windows_v8.npz")

TARGET_FS = 250.0
WIN_SEC   = 8.0       # 8 s
WIN_LEN   = int(TARGET_FS * WIN_SEC)  # 2000 muestras

# -------------------------
# Lista de NO_SHOCK duros
# -------------------------
NO_SHOCK_HARD = {
    # --- MITDB: taquis feas, bigeminismo, casi-TV ---
    "mitdb": [
        "100",   # sinusal/rápido
        "200",   # bigeminismo ventricular
        "201",   # taquicardia sinusal / pacing
        "203",   # bigeminismo
        "205",   # PVCs frecuentes / runs
        "208",   # SVT / runs ventriculares cortos
        "232",   # ritmo rápido no shock
        "233",   # AF/flutter rápido
        "234",   # SVT aberrante muy fea
    ],

    # --- EDB: isquemia / ST-T muy agresivos, NO shock ---
    "edb": [
        "e0105",
        "e0106",
        "e0112",
        "e0115",
        "e0202",
        "e0302",
        "e0403",
        "e0612",   # nuestro monstruo: reeducación NO_SHOCK
    ],

    # --- AFDB: AF con RVR rápida, QRS ancho (NO shock) ---
    "afdb": [
        "04043",
        "04048",
        "04126",
        "05091",
    ],

    # --- SVDB: SVT / flutter / MAT feos, NO shock ---
    "svdb": [
        "800",
        "809",
        "825",
        "849",
    ],

    # --- TWADB: TWA / torsades incipiente pre-FV (NO shock aún) ---
    "twadb": [
        "twa01",
        "twa02",
        "twa03",
        "twa04",
        "twa06",
        "twa08",
        "twa09",
    ],

    # --- FANTASIA: variabilidad / artefacto rítmico ---
    "fantasia": [
        "f1o01",
        "f1o02",
    ],
}


def load_resample_250(db_path: Path, rec_name: str):
    """Carga un registro y lo re-muestrea a 250 Hz si hace falta."""
    rec = wfdb.rdrecord(str(db_path / rec_name))
    sig = rec.p_signal[:, 0].astype(np.float32)
    fs  = float(rec.fs)

    if abs(fs - TARGET_FS) > 1e-3:
        sig_res, _ = processing.resample_sig(sig, fs, TARGET_FS)
        sig = sig_res.astype(np.float32)
        fs  = TARGET_FS

    return sig, fs


def extract_windows(sig: np.ndarray, fs: float) -> np.ndarray:
    """
    Extrae ventanas de 8 s (2000 muestras a 250 Hz),
    sin solape (por simplicidad), normalizadas por ventana.
    """
    win_len = WIN_LEN
    if fs != TARGET_FS:
        raise ValueError(f"fs={fs}, esperado {TARGET_FS}")

    n = len(sig)
    if n < win_len:
        return np.empty((0, win_len), dtype=np.float32)

    windows = []
    for start in range(0, n - win_len + 1, win_len):
        w = sig[start:start + win_len]

        if np.any(np.isnan(w)):
            continue

        m = float(np.mean(w))
        s = float(np.std(w) + 1e-6)
        w_norm = (w - m) / s

        windows.append(w_norm.astype(np.float32))

    if not windows:
        return np.empty((0, win_len), dtype=np.float32)

    return np.stack(windows, axis=0)


def main():
    X_list = []
    y_list = []
    db_meta = []
    rec_meta = []

    for db, recs in NO_SHOCK_HARD.items():
        db_path = DB_ROOT / db
        if not db_path.exists():
            print(f"⚠️  Base no encontrada: {db_path} -> se ignora")
            continue

        for rec in recs:
            try:
                print(f"NO_SHOCK duro -> {db}/{rec}")
                sig, fs = load_resample_250(db_path, rec)
                win = extract_windows(sig, fs)

                if win.shape[0] == 0:
                    print(f"   ⚠️  Sin ventanas válidas en {db}/{rec}")
                    continue

                X_list.append(win)
                y_list.append(np.zeros(win.shape[0], dtype=np.int8))
                db_meta.extend([db] * win.shape[0])
                rec_meta.extend([rec] * win.shape[0])

                print(f"   Añadidas {win.shape[0]} ventanas")
            except Exception as e:
                print(f"⚠️  Error en {db}/{rec}: {e}")

    if not X_list:
        print("❌ No se generó ninguna ventana. Revisa las rutas/DBs.")
        return

    X = np.vstack(X_list)      # (N, 2000)
    y = np.concatenate(y_list) # (N,)

    db_meta_arr  = np.array(db_meta, dtype="U16")
    rec_meta_arr = np.array(rec_meta, dtype="U16")

    np.savez_compressed(OUT_PATH, X=X, y=y, db=db_meta_arr, rec=rec_meta_arr)

    print("\n✅ DATASET NO_SHOCK DURO CREADO")
    print("   Archivo:", OUT_PATH)
    print("   X:", X.shape)
    print("   y:", y.shape)
    print("   NO_SHOCK (label=0):", int(np.sum(y == 0)))


if __name__ == "__main__":
    main()