#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Preprocesado RAW para la CNN V8P.
Aquí vive la función prep_cnn_input_v8p(), que el Brain V8P importará.
"""

import numpy as np
import scipy.signal


def prep_cnn_input_v8p(sig_250, fs=250.0):
    """
    Prepara ventana cruda para la CNN V8P:
      - 8 segundos (2000 muestras)
      - normalización z-score
      - reshape (1, 2000, 1)
    """
    sig_250 = np.asarray(sig_250, dtype=np.float32).flatten()
    target_len = int(8.0 * fs)  # 2000 samples

    # Resample si la longitud no coincide
    if len(sig_250) != target_len:
        sig_250 = scipy.signal.resample(sig_250, target_len).astype(np.float32)

    # Normalización z-score
    m = float(np.mean(sig_250))
    s = float(np.std(sig_250) + 1e-9)
    sig_250 = (sig_250 - m) / s

    # Formato CNN (batch, time, channels)
    return sig_250.reshape(1, target_len, 1).astype(np.float32)