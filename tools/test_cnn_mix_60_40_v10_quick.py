#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import wfdb
import tensorflow as tf
from pathlib import Path

DB_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet")
CNN_MODEL_PATH = "/Volumes/Crucial_X9/Proyecto/hope_pro/train/models/pintos_shock_v10_cnn_mix_60_40.keras"

# Misma lista de “campo de batalla” del hard training
TEST_RECORDS = [
    # --- MITDB: NO_SHOCK duros ---
    ("mitdb", "100"),
    ("mitdb", "200"),
    ("mitdb", "201"),
    ("mitdb", "203"),
    ("mitdb", "205"),
    ("mitdb", "208"),
    ("mitdb", "232"),
    ("mitdb", "233"),
    ("mitdb", "234"),

    # --- EDB ---
    ("edb", "e0105"),
    ("edb", "e0106"),
    ("edb", "e0112"),
    ("edb", "e0115"),
    ("edb", "e0202"),
    ("edb", "e0302"),
    ("edb", "e0403"),
    ("edb", "e0612"),

    # --- AFDB ---
    ("afdb", "04043"),
    ("afdb", "04048"),
    ("afdb", "04126"),
    ("afdb", "05091"),

    # --- SVDB ---
    ("svdb", "800"),
    ("svdb", "809"),
    ("svdb", "825"),
    ("svdb", "849"),

    # --- TWADB ---
    ("twadb", "twa01"),
    ("twadb", "twa02"),
    ("twadb", "twa03"),
    ("twadb", "twa04"),
    ("twadb", "twa06"),
    ("twadb", "twa08"),
    ("twadb", "twa09"),

    # --- FANTASIA ---
    ("fantasia", "f1o01"),
    ("fantasia", "f1o02"),

    # --- SHOCK puros para control ---
    ("mitdb", "207"),
    ("vfdb", "418"),
    ("vfdb", "419"),
    ("vfdb", "420"),
    ("vfdb", "421"),
    ("vfdb", "422"),
    ("vfdb", "423"),
    ("vfdb", "424"),
    ("vfdb", "425"),
    ("cudb", "cu01"),
    ("cudb", "cu02"),
    ("cudb", "cu03"),
    ("cudb", "cu34"),
    ("cudb", "cu35"),
]

WIN_LEN = 2000  # 8 s a 250 Hz (como el entrenamiento v10)

print("📦 Cargando modelo CNN v10 (MIX 60/40)...")
cnn = tf.keras.models.load_model(CNN_MODEL_PATH)
print("Salidas del modelo:", cnn.output_names)

print("\n========================")
print("🧪 TEST RÁPIDO CNN v10")
print("========================\n")

def get_shock_prob(pred):
    """Soporta [shock] o [shock, tipo]."""
    if isinstance(pred, list):
        # asumimos pred[0] = shock
        p = pred[0]
    else:
        p = pred
    # p shape: (N, 1) o (N,)
    p = np.array(p).reshape(-1)
    return p

for db, rec in TEST_RECORDS:
    rec_path = DB_ROOT / db / rec

    try:
        record = wfdb.rdrecord(str(rec_path))
    except Exception as e:
        print(f"❌ No se puede leer {db}/{rec}: {e}")
        continue

    sig = record.p_signal[:, 0].astype(np.float32)
    n = len(sig)

    if n < WIN_LEN:
        print(f"⚠️  {db}/{rec}: señal demasiado corta ({n} muestras)")
        continue

    # cortamos en ventanas consecutivas de 8 s
    n_win = n // WIN_LEN
    sig = sig[: n_win * WIN_LEN]
    sig_2d = sig.reshape(n_win, WIN_LEN)

    # normalización por ventana (como siempre)
    sig_norm = (sig_2d - sig_2d.mean(axis=1, keepdims=True)) / (
        sig_2d.std(axis=1, keepdims=True) + 1e-9
    )

    x_cnn = sig_norm[..., np.newaxis]  # (n_win, 2000, 1)

    pred = cnn.predict(x_cnn, verbose=0)
    p = get_shock_prob(pred)  # (n_win,)

    if p.size == 0:
        print(f"⚠️  {db}/{rec}: sin ventanas")
        continue

    thr1 = (p >= 0.5).mean()
    thr2 = (p >= 0.8).mean()
    thr3 = (p >= 0.9).mean()

    print(f"🔬 {db}/{rec}")
    print(f"   Ventanas: {p.size}")
    print(f"   p_cnn mean={p.mean():.4f} | min={p.min():.4f} | max={p.max():.4f}")
    print(f"   % ventanas p>=0.50: {100*thr1:5.1f}%")
    print(f"   % ventanas p>=0.80: {100*thr2:5.1f}%")
    print(f"   % ventanas p>=0.90: {100*thr3:5.1f}%\n")
