#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import wfdb
import numpy as np
from dea_core.engine_v7 import PintosSDK

# ------------------------------------------
# CONFIG
# ------------------------------------------
RECORD = "200"
FS_TARGET = 250
TRAMO_INICIO = 60      # segundos
TRAMO_FIN = 300        # segundos
WINDOW_SIZE = 8        # s
STEP = 2               # s

# ------------------------------------------
# LOAD RECORD
# ------------------------------------------
print(f"==> Cargando MIT-BIH {RECORD}...")

rec = wfdb.rdrecord(f"mitdb/{RECORD}")
fs = rec.fs
sig = rec.p_signal[:,0]   # lead único
print(f"   Señal original: {len(sig)} muestras @ {fs} Hz")

# Resample si hace falta
if fs != FS_TARGET:
    from scipy.signal import resample
    target_len = int(len(sig) * (FS_TARGET/fs))
    sig = resample(sig, target_len)
    fs = FS_TARGET
    print(f"   → Resample a {fs} Hz | {len(sig)} muestras")

# Cortar tramo
i0 = int(TRAMO_INICIO * fs)
i1 = int(TRAMO_FIN * fs)
sig = sig[i0:i1]
print(f"   Tramo usado: {TRAMO_INICIO}s → {TRAMO_FIN}s | {len(sig)} muestras")

# ------------------------------------------
# ENGINE
# ------------------------------------------
sdk = PintosSDK(debug=False)
sdk.reset()

# ------------------------------------------
# PROCESS WINDOWS
# ------------------------------------------
win = int(WINDOW_SIZE * fs)
step = int(STEP * fs)

print("\n=== RESULTADOS FIJOS MIT200 (Determinista) ===")
t_sec = TRAMO_INICIO

for i in range(0, len(sig)-win, step):
    w = sig[i:i+win]
    out = sdk.analyze(w, t_now=t_sec)
    print(f"t={t_sec:6.1f}s | p_rf={out['p_rf']:.3f} | p_cnn={out['p_cnn']:.3f} "
          f"| p_ens={out['p_ens']:.3f} | ratio={out['ratio']:.3f} | "
          f"debt={out['debt']:.3f} | dec={out['decision']}")
    t_sec += STEP
