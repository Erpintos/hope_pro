#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SHOCK_FEATURES_V5
-----------------
Extractor de características para el clasificador SHOCK V5.

Incluye:
  - Features clásicas simples (energía, longitud de línea, ZCR)
  - Complejidad tipo Lempel-Ziv (proxy rápido)
  - Dispersión en espacio de fases (Takens simplificado)
  - Inestabilidad de frecuencia instantánea (Hilbert)

Pensado para:
  - RF multibase
  - Cálculo ligero compatible con entorno embebido
"""

import numpy as np
from scipy.signal import hilbert


def _normalize_segment(sig: np.ndarray) -> np.ndarray:
    """Normalización robusta [-1, 1]."""
    sig = np.asarray(sig, dtype=float).ravel()
    m = np.max(np.abs(sig))
    if m > 1e-6:
        sig = sig / m
    return sig


# -------------------------------------------------------------------------
# 1. PROXY DE COMPLEJIDAD (tipo Lempel-Ziv)
# -------------------------------------------------------------------------
def calc_lz_proxy(signal: np.ndarray) -> float:
    """
    Proxy rápido para complejidad tipo Lempel-Ziv.

    Idea:
      - Binariza la señal respecto a la media.
      - Cuenta cuántos cambios de estado hay (0->1 o 1->0).
      - Devuelve changes / N (0 = señal plana, ~1 = muy caótica).
    """
    sig = np.asarray(signal, dtype=float).ravel()
    if sig.size < 3:
        return 0.0

    mean_val = np.mean(sig)
    seq = (sig > mean_val).astype(np.int8)

    diffs = np.diff(seq)
    changes = np.sum(np.abs(diffs))
    lz_proxy = changes / float(len(seq))

    return float(lz_proxy)


# -------------------------------------------------------------------------
# 2. ESPACIO DE FASES (TAKENS SIMPLIFICADO)
# -------------------------------------------------------------------------
def calc_phase_space_spread(signal: np.ndarray, delay: int = 6) -> float:
    """
    Mide cuánta área ocupa la señal en espacio de fases (x(t), x(t-delay)).

    delay ~ 6 muestras ~ 24ms a 250 Hz.
    - TV: trayectorias casi circulares, radio estable -> std pequeño.
    - FV: nube difusa -> std grande.
    """
    sig = np.asarray(signal, dtype=float).ravel()
    n = len(sig)
    if n <= delay + 2:
        return 0.0

    x = sig[:-delay]
    y = sig[delay:]

    radius = np.sqrt(x ** 2 + y ** 2)
    return float(np.std(radius))


# -------------------------------------------------------------------------
# 3. INESTABILIDAD DE FRECUENCIA INSTANTÁNEA (HILBERT)
# -------------------------------------------------------------------------
def calc_hilbert_instability(signal: np.ndarray, fs: float) -> float:
    """
    Mide la inestabilidad de la frecuencia instantánea.

    - TV: frecuencia muy estable -> std(inst_freq) pequeña.
    - FV: frecuencia "saltarina" -> std(inst_freq) grande.
    """
    sig = np.asarray(signal, dtype=float).ravel()
    if sig.size < 5:
        return 0.0

    try:
        analytic = hilbert(sig)
    except Exception:
        # Si algo falla (ej. longitudes raras), devolvemos 0.
        return 0.0

    phase = np.unwrap(np.angle(analytic))
    # Derivada discreta de la fase
    d_phase = np.diff(phase)
    inst_freq = (d_phase / (2.0 * np.pi)) * float(fs)

    if inst_freq.size < 2:
        return 0.0

    return float(np.std(inst_freq))


# -------------------------------------------------------------------------
# 4. EXTRACTOR PRINCIPAL V5
# -------------------------------------------------------------------------
def extract_shock_features_v5(segment, fs: float):
    """
    Devuelve vector de features V5 para una ventana de ECG.

    Inputs:
      segment : array-like, ventana de ECG (1 canal)
      fs      : frecuencia de muestreo (Hz)

    Output:
      np.ndarray shape (n_features,)
    """
    fs = float(fs)
    sig = _normalize_segment(np.asarray(segment, dtype=float))

    n = len(sig)
    if n < 10:
        # Ventana demasiado pequeña, devolvemos todo a cero.
        return np.zeros(6, dtype=float)

    # --- Features clásicas básicas ---
    # Energía media
    energy = np.sum(sig ** 2) / n

    # Longitud de línea normalizada
    line_len = np.sum(np.abs(np.diff(sig))) / n

    # Zero-Crossing Rate (proporción de cruces por cero)
    zc = ((sig[:-1] * sig[1:]) < 0).sum()
    zcr = zc / float(n)

    # --- Features avanzadas ---
    complexity = calc_lz_proxy(sig)
    phase_spread = calc_phase_space_spread(sig, delay=6)
    freq_instab = calc_hilbert_instability(sig, fs=fs)

    feats = np.array(
        [
            energy,
            line_len,
            zcr,
            complexity,
            phase_spread,
            freq_instab,
        ],
        dtype=float,
    )

    return feats