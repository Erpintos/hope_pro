#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_cnn_noshock_v9_hard.py
---------------------------
Evalúa el nuevo NO_SHOCK guardian v9 en los episodios NO_SHOCK duros.

Mide:
  - media p_cnn
  - min / max
  - nº ventanas con p_cnn > 0.9 (aún "locas")
"""

import numpy as np
import wfdb
from wfdb import processing
from pathlib import Path
import tensorflow as tf

# -------------------------
# Paths
# -------------------------
DB_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet")

MODEL_PATH = Path(
    "/Volumes/Crucial_X9/Proyecto/hope_pro/train/models/"
    "pintos_shock_v9_cnn_noshock_guardian_hard.keras"
)

TARGET_FS = 250.0
WIN_SEC   = 8.0
WIN_LEN   = int(TARGET_FS * WIN_SEC)   # 2000

# -------------------------
# Mismos NO_SHOCK duros que el build
# -------------------------
NO_SHOCK_HARD = {
    "mitdb": [
        "100",
        "200",
        "201",
        "203",
        "205",
        "208",
        "232",
        "233",
        "234",
    ],
    "edb": [
        "e0105",
        "e0106",
        "e0112",
        "e0115",
        "e0202",
        "e0302",
        "e0403",
        "e0612",
    ],
    "afdb": [
        "04043",
        "04048",
        "04126",
        "05091",
    ],
    "svdb": [
        "800",
        "809",
        "825",
        "849",
    ],
    "twadb": [
        "twa01",
        "twa02",
        "twa03",
        "twa04",
        "twa06",
        "twa08",
        "twa09",
    ],
    "fantasia": [
        "f1o01",
        "f1o02",
    ],
}


def load_resample_250(db_path: Path, rec_name: str):
    rec = wfdb.rdrecord(str(db_path / rec_name))
    sig = rec.p_signal[:, 0].astype(np.float32)
    fs  = float(rec.fs)

    if abs(fs - TARGET_FS) > 1e-3:
        sig_res, _ = processing.resample_sig(sig, fs, TARGET_FS)
        sig = sig_res.astype(np.float32)
        fs  = TARGET_FS

    return sig, fs


def extract_windows(sig: np.ndarray, fs: float):
    if fs != TARGET_FS:
        raise ValueError(f"fs={fs}, esperado {TARGET_FS}")

    n = len(sig)
    if n < WIN_LEN:
        return np.empty((0, WIN_LEN), dtype=np.float32)

    wins = []
    for start in range(0, n - WIN_LEN + 1, WIN_LEN):
        w = sig[start:start + WIN_LEN]
        if np.any(np.isnan(w)):
            continue
        m = float(np.mean(w))
        s = float(np.std(w) + 1e-6)
        w_norm = (w - m) / s
        wins.append(w_norm.astype(np.float32))

    if not wins:
        return np.empty((0, WIN_LEN), dtype=np.float32)

    return np.stack(wins, axis=0)


def main():
    print("📦 Cargando modelo NO_SHOCK v9...")
    cnn = tf.keras.models.load_model(MODEL_PATH)
    print("Salidas:", cnn.output_names)

    print("\n===============================")
    print("🧪 TEST NO_SHOCK DURO v9")
    print("===============================")

    for db, recs in NO_SHOCK_HARD.items():
        db_path = DB_ROOT / db
        if not db_path.exists():
            print(f"\n⚠️  Base no encontrada: {db_path} -> se ignora")
            continue

        for rec in recs:
            try:
                print(f"\n🔬 {db}/{rec}")
                sig, fs = load_resample_250(db_path, rec)
                W = extract_windows(sig, fs)
                if W.shape[0] == 0:
                    print("   ⚠️  Sin ventanas válidas")
                    continue

                W_in = W[..., np.newaxis]   # (N, 2000, 1)
                out = cnn.predict(W_in, verbose=0)

                # salida 'shock' (binaria)
                if isinstance(out, list):
                    p = out[0].reshape(-1)
                else:
                    p = out.reshape(-1)

                p = p.astype(np.float32)

                mean_p = float(np.mean(p))
                min_p  = float(np.min(p))
                max_p  = float(np.max(p))
                n_high = int(np.sum(p > 0.9))

                print(f"   Ventanas: {len(p)}")
                print(f"   p_cnn mean={mean_p:.4f} | min={min_p:.4f} | max={max_p:.4f}")
                print(f"   Ventanas con p_cnn > 0.90: {n_high}")

            except Exception as e:
                print(f"   ❌ Error en {db}/{rec}: {e}")


if __name__ == "__main__":
    main()