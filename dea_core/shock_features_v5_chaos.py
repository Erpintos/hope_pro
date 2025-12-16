# dea_core/shock_features_v5_chaos.py
# -*- coding: utf-8 -*-

"""
Features V5 (Caos / Complejidad) para PINTOS-DEA.

Idea:
  - Reutilizar features V4 (espectro, amplitud, etc.).
  - Añadir bloque de métricas de dinámica no lineal:
      * Sample Entropy (SampEn)
      * Poincaré (SD1, SD2)
      * DFA (alpha)
      * Hilbert (freq inst. media y std)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from .shock_features_v4 import extract_shock_features_v4


# -------------------------------------------------------
#  UTILIDADES BÁSICAS
# -------------------------------------------------------

def _safe_std(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size == 0:
        return 0.0
    return float(np.std(x))


def _coarse_grain(sig: np.ndarray, scale: int) -> np.ndarray:
    """
    Coarse-graining simple para Entropía Multiescala.
    """
    sig = np.asarray(sig, float)
    if scale <= 1 or sig.size < scale:
        return sig.copy()

    n = sig.size // scale
    if n == 0:
        return sig.copy()

    reshaped = sig[: n * scale].reshape(n, scale)
    return reshaped.mean(axis=1)


# -------------------------------------------------------
#  SAMPLE ENTROPY (SampEn, versión robusta)
# -------------------------------------------------------

def _sample_entropy(x: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """
    SampEn(m, r) básico.
    m: embedding dimension
    r_factor: r = r_factor * std(x)
    """
    x = np.asarray(x, float)
    N = x.size
    if N <= m + 1:
        return 0.0

    std_x = np.std(x)
    if std_x <= 1e-12:
        return 0.0

    r = r_factor * std_x

    def _phi(mm: int) -> float:
        # vectors of length mm
        Xm = np.array([x[i : i + mm] for i in range(N - mm + 1)])
        C = 0
        # Chequeo por distancia Chebyshev
        for i in range(Xm.shape[0]):
            dist = np.max(np.abs(Xm[i + 1 :] - Xm[i]), axis=1)
            C += np.sum(dist <= r)
        # normalizar
        denom = (N - mm + 1) * (N - mm)
        if denom == 0:
            return 0.0
        return C / float(denom)

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)

    if phi_m <= 1e-12 or phi_m1 <= 1e-12:
        return 0.0

    return float(-np.log(phi_m1 / phi_m))


# -------------------------------------------------------
#  POINCARÉ (SD1, SD2) – sobre diferencias sucesivas
# -------------------------------------------------------

def _poincare_sd1_sd2(x: np.ndarray) -> tuple[float, float]:
    """
    SD1 y SD2 de Poincaré usando serie x[n].
    Normalmente se usa RR, pero en ausencia de RR usamos ventana ECG
    suavizada / filtro previo.
    """
    x = np.asarray(x, float)
    if x.size < 3:
        return 0.0, 0.0

    x1 = x[:-1]
    x2 = x[1:]
    diff = x2 - x1
    sd1 = np.std(diff) / np.sqrt(2.0)
    sd2 = np.sqrt(2.0 * np.std(x1) ** 2 - sd1 ** 2)
    return float(sd1), float(sd2)


# -------------------------------------------------------
#  DFA (Detrended Fluctuation Analysis) – alpha
# -------------------------------------------------------

def _dfa_alpha(x: np.ndarray, min_scale: int = 4, max_scale: int = 16) -> float:
    """
    DFA simple: devuelve el exponente de escala alpha.
    Rangos pequeños para ventana corta (8 s).
    """
    x = np.asarray(x, float)
    N = x.size
    if N < max_scale * 2:
        return 0.0

    # 1. Integrar la señal centrada
    x_centered = x - np.mean(x)
    y = np.cumsum(x_centered)

    scales = np.arange(min_scale, max_scale + 1, 1, dtype=int)
    F = []

    for s in scales:
        n_segments = N // s
        if n_segments < 2:
            continue
        F_s = []
        for v in range(n_segments):
            seg = y[v * s : (v + 1) * s]
            t = np.arange(s)
            # ajuste lineal (recta)
            coeffs = np.polyfit(t, seg, 1)
            trend = np.polyval(coeffs, t)
            F_s.append(np.sqrt(np.mean((seg - trend) ** 2)))
        if len(F_s) > 0:
            F.append(np.sqrt(np.mean(np.array(F_s) ** 2)))

    if len(F) < 2:
        return 0.0

    scales = np.array(scales[: len(F)], float)
    F = np.array(F, float)

    # 2. Ajuste en log-log
    log_s = np.log(scales)
    log_F = np.log(F)
    # regresión lineal simple
    A = np.vstack([log_s, np.ones_like(log_s)]).T
    alpha, _ = np.linalg.lstsq(A, log_F, rcond=None)[0]
    return float(alpha)


# -------------------------------------------------------
#  HILBERT: frecuencia instantánea (media y std)
# -------------------------------------------------------

def _hilbert_inst_freq_stats(x: np.ndarray, fs: float) -> tuple[float, float]:
    """
    Frecuencia instantánea media y std basada en transformada de Hilbert.
    """
    x = np.asarray(x, float)
    if x.size < 10:
        return 0.0, 0.0

    analytic = hilbert(x)
    phase = np.unwrap(np.angle(analytic))
    inst_freq = np.diff(phase) * fs / (2.0 * np.pi)

    if inst_freq.size == 0:
        return 0.0, 0.0

    return float(np.mean(inst_freq)), float(np.std(inst_freq))


# -------------------------------------------------------
#  FEATURESET V5 = V4 + BLOQUE CAOS
# -------------------------------------------------------

def extract_shock_features_v5_chaos(segment: np.ndarray, fs: float) -> np.ndarray:
    """
    Devuelve vector de features:

      [ features_v4 ...,
        sampen,
        sd1, sd2,
        dfa_alpha,
        hilbert_f_mean,
        hilbert_f_std ]

    Mantiene compatibilidad: los primeros elementos son EXACTAMENTE
    los de extract_shock_features_v4.
    """
    seg = np.asarray(segment, float)

    # --- Base V4 ---
    base_feats = np.asarray(extract_shock_features_v4(seg, fs), dtype=float)

    # Normalización sencilla para análisis de complejidad
    if np.max(np.abs(seg)) > 0:
        sig_norm = seg / np.max(np.abs(seg))
    else:
        sig_norm = seg.copy()

    # --- Bloque Caos / Complejidad ---
    sampen = _sample_entropy(sig_norm, m=2, r_factor=0.2)
    sd1, sd2 = _poincare_sd1_sd2(sig_norm)
    dfa_alpha = _dfa_alpha(sig_norm, min_scale=4, max_scale=16)
    h_f_mean, h_f_std = _hilbert_inst_freq_stats(sig_norm, fs)

    chaos_feats = np.array(
        [sampen, sd1, sd2, dfa_alpha, h_f_mean, h_f_std], dtype=float
    )

    return np.concatenate([base_feats, chaos_feats], axis=0)