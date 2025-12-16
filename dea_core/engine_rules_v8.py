#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import numpy as np
import scipy.signal


@dataclass
class V8Config:
    fs_ref: float = 250.0

    # Amplitud (mV) – valores razonables para una derivación AED
    amp_guard_min: float = 0.3      # < 0.3 mV → asistolia / no choqueable
    amp_coarse_min: float = 1.0     # ≥ 1.0 mV → FV coarse / TV robusta

    # Espectro
    df_min: float = 5.0             # Hz
    df_max: float = 7.0             # Hz
    pow_4_10_min: float = 0.60      # ≥ 60% energía en 4–10 Hz
    spec_ent_max: float = 4.5       # bits aprox → por debajo “caos organizado”

    # QRS ancho
    qrs_veto_ms: float = 100.0      # si QRS < 100 ms → veto a TV pura

    # Scoring semáforo
    pts_amp_block: int = 40         # si cae por debajo de amp_guard → bloquea casi todo
    pts_df_block: int = 30
    pts_spectrum_ok: int = 25
    pts_amp_ok: int = 25
    pts_instability: int = 30
    pts_qrs_veto: int = 40          # resta cuando QRS estrecho

    # Umbrales decisión
    score_green: int = 80           # ≥ 80 → SHOCK
    score_yellow: int = 50          # 50–79 → AMBAR
    # < 50 → NO SHOCK

    # Histéresis simple
    green_release_windows: int = 3  # ventanas limpias para salir de GREEN
    yellow_release_windows: int = 2 # ventanas limpias para salir de YELLOW


def _resample_to_fs(sig: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    sig = np.asarray(sig, dtype=np.float32).flatten()
    fs_in = float(fs_in)
    if abs(fs_in - fs_out) < 1.0:
        return sig
    new_len = int(len(sig) * fs_out / fs_in)
    return scipy.signal.resample(sig, new_len).astype(np.float32)


# ----------------- MÉTRICAS BÁSICAS V8 ----------------- #

def compute_amp_ptp(sig_250: np.ndarray, fs: float, last_sec: float = 4.0) -> float:
    """
    Amplitud pico-a-pico (en mV) en los últimos 'last_sec' segundos.
    Asumimos que la señal ya está en mV o en unidades proporcionales (como el resto del sistema).
    """
    sig = np.asarray(sig_250, dtype=np.float32).flatten()
    fs = float(fs)
    n_last = int(last_sec * fs)
    if n_last <= 0 or len(sig) < max(n_last, int(1.0 * fs)):
        # si la ventana es demasiado pequeña, usamos todo
        seg = sig
    else:
        seg = sig[-n_last:]
    amp = float(np.ptp(seg))  # max - min
    if not np.isfinite(amp):
        return 0.0
    return amp


def compute_spectral_metrics(sig_250: np.ndarray, fs: float) -> Tuple[float, float, float]:
    """
    Devuelve (df_hz, pow_4_10, spec_ent)
      - df_hz: frecuencia dominante en 0.5–20 Hz
      - pow_4_10: % energía en 4–10 Hz (0–1)
      - spec_ent: entropía espectral (bits)
    """
    sig = np.asarray(sig_250, dtype=np.float32).flatten()
    fs = float(fs)

    if len(sig) < int(1.0 * fs):
        return 0.0, 0.0, 0.0

    # Ventana para reducir leakage
    win = np.hanning(len(sig)).astype(np.float32)
    sigw = sig * win

    # FFT
    fft = np.fft.rfft(sigw)
    pow_spec = np.abs(fft) ** 2
    freqs = np.fft.rfftfreq(len(sigw), d=1.0 / fs)

    # Limites generales
    band_lo = 0.5
    band_hi = 20.0
    idx_band = np.where((freqs >= band_lo) & (freqs <= band_hi))[0]
    if len(idx_band) == 0:
        return 0.0, 0.0, 0.0

    pow_band = pow_spec[idx_band]
    freqs_band = freqs[idx_band]

    total_pow = np.sum(pow_band)
    if total_pow <= 0:
        return 0.0, 0.0, 0.0

    # DF (dominant frequency) en banda 0.5–20 Hz
    i_max = int(np.argmax(pow_band))
    df_hz = float(freqs_band[i_max])

    # Potencia 4–10 Hz relativa
    idx_4_10 = np.where((freqs_band >= 4.0) & (freqs_band <= 10.0))[0]
    if len(idx_4_10) == 0:
        pow_4_10 = 0.0
    else:
        pow_4_10 = float(np.sum(pow_band[idx_4_10]) / total_pow)

    # Entropía espectral
    p = pow_band / total_pow
    p = p[p > 0]
    spec_ent = float(-np.sum(p * np.log2(p)))

    return df_hz, pow_4_10, spec_ent


def estimate_qrs_width_ms(sig_250: np.ndarray, fs: float) -> float:
    """
    Estimación muy simple de ancho QRS:
      - busca el pico máximo de |x|
      - mide la anchura donde |x| > 50% de ese pico
    No es clínico, pero sirve como guardia para episodios muy claros.
    """
    sig = np.asarray(sig_250, dtype=np.float32).flatten()
    fs = float(fs)

    if len(sig) < int(0.3 * fs):  # <300 ms → demasiado corta
        return 0.0

    x = np.abs(sig)
    i_peak = int(np.argmax(x))
    peak = float(x[i_peak])
    if peak <= 0:
        return 0.0

    thr = 0.5 * peak

    # extiende a izquierda
    i_left = i_peak
    while i_left > 0 and x[i_left] >= thr:
        i_left -= 1

    # extiende a derecha
    i_right = i_peak
    while i_right < len(x) - 1 and x[i_right] >= thr:
        i_right += 1

    width_samples = max(1, i_right - i_left)
    width_ms = 1000.0 * width_samples / fs
    return float(width_ms)


def update_instability_score(prev_score: float,
                             rr_mean: float | None,
                             rr_std: float | None,
                             df_hz: float,
                             morph_stability: float | None) -> float:
    """
    Score 0–100.
      - Sube cuando:
          * FC alta (rr_mean bajo)
          * rr_std alto (ritmo inestable)
          * df_hz se va a zona ventricular (>= 3.5–4 Hz)
          * morph_stability baja (caos morfológico)
      - Baja lentamente si todo está tranquilo.
    """
    score = float(prev_score)
    if not np.isfinite(score):
        score = 0.0

    # Decaimiento suave (memoria)
    score *= 0.9

    # Factores de riesgo
    bump = 0.0

    # FC alta → rr_mean pequeño
    if rr_mean is not None and rr_mean > 0:
        # RR en segundos
        fc = 60.0 / rr_mean
        if fc >= 150:
            bump += 20.0
        elif fc >= 120:
            bump += 10.0

    # Variabilidad RR
    if rr_std is not None and rr_std > 0:
        # Alta variabilidad → inestabilidad
        if rr_std > 0.15:
            bump += 10.0
        elif rr_std > 0.10:
            bump += 5.0

    # DF en zona ventricular
    if df_hz >= 4.0:
        bump += 10.0
    if df_hz >= 6.0:
        bump += 5.0

    # Morfología poco estable
    if morph_stability is not None:
        if morph_stability < 0.4:
            bump += 10.0
        elif morph_stability < 0.6:
            bump += 5.0

    score += bump
    score = float(np.clip(score, 0.0, 100.0))
    return score


# ----------------- SEMÁFORO V8 ----------------- #

def v8_semaphore(p_rf: float,
                 p_cnn: float,
                 amp_ptp: float,
                 df_hz: float,
                 pow_4_10: float,
                 spec_ent: float,
                 qrs_width_ms: float,
                 instability_score: float,
                 sqi: float | None,
                 rcp_flag: bool,
                 prev_state: str,
                 clean_streak: int,
                 cfg: V8Config | None = None) -> Dict[str, Any]:
    """
    Devuelve:
      {
        "state": "GREEN"|"YELLOW"|"RED"|"PAUSE_RCP"|"BAD_SIGNAL",
        "score": int,
        "reasons": [strings],
        "next_clean_streak": int
      }
    """
    if cfg is None:
        cfg = V8Config()

    reasons: List[str] = []
    score = 0

    # 1) Guardias duros: RCP y calidad de señal
    if rcp_flag:
        return {
            "state": "PAUSE_RCP",
            "score": 0,
            "reasons": ["RCP_DETECTED"],
            "next_clean_streak": 0,
        }

    if sqi is not None and sqi < 0.3:
        return {
            "state": "BAD_SIGNAL",
            "score": 0,
            "reasons": ["LOW_SQI"],
            "next_clean_streak": 0,
        }

    # 2) Amplitud mínima (bloque asistolia / FV fina no viable)
    if amp_ptp < cfg.amp_guard_min:
        reasons.append(f"AMP_TOO_LOW({amp_ptp:.2f}mV)")
        score -= cfg.pts_amp_block
    else:
        reasons.append(f"AMP_OK({amp_ptp:.2f}mV)")
        if amp_ptp >= cfg.amp_coarse_min:
            score += cfg.pts_amp_ok

    # 3) Espectro: DF + banda 4–10 Hz + entropía
    if cfg.df_min <= df_hz <= cfg.df_max and pow_4_10 >= cfg.pow_4_10_min and spec_ent <= cfg.spec_ent_max:
        score += cfg.pts_spectrum_ok
        reasons.append(
            f"SPECTRUM_FV(df={df_hz:.1f}Hz,p4_10={pow_4_10:.2f},ent={spec_ent:.2f})"
        )
    else:
        # Penalización suave si espectro no cuadra con FV coarse
        score -= cfg.pts_df_block
        reasons.append(
            f"SPECTRUM_MISMATCH(df={df_hz:.1f}Hz,p4_10={pow_4_10:.2f},ent={spec_ent:.2f})"
        )

    # 4) QRS ancho vs estrecho (veto a TV con QRS < 100 ms)
    if 0.0 < qrs_width_ms < cfg.qrs_veto_ms:
        score -= cfg.pts_qrs_veto
        reasons.append(f"QRS_NARROW_VETO({qrs_width_ms:.0f}ms)")
    elif qrs_width_ms >= cfg.qrs_veto_ms:
        reasons.append(f"QRS_WIDE_SUPPORT({qrs_width_ms:.0f}ms)")
        # le damos un pequeño empujón positivo
        score += int(cfg.pts_qrs_veto / 2)

    # 5) Instability score: sube cuando el paciente “se ha ido calentando”
    if instability_score >= 70:
        score += cfg.pts_instability
        reasons.append(f"HIGH_INSTABILITY({instability_score:.0f})")
    elif instability_score >= 40:
        score += int(cfg.pts_instability / 2)
        reasons.append(f"MOD_INSTABILITY({instability_score:.0f})")
    else:
        reasons.append(f"LOW_INSTABILITY({instability_score:.0f})")

    # 6) Mezcla con p_ens (p_rf + p_cnn)
    p_ens = 0.7 * float(p_rf) + 0.3 * float(p_cnn)
    if p_ens >= 0.9:
        score += 20
        reasons.append(f"P_ENS_VERY_HIGH({p_ens:.2f})")
    elif p_ens >= 0.7:
        score += 10
        reasons.append(f"P_ENS_HIGH({p_ens:.2f})")
    elif p_ens <= 0.3:
        score -= 10
        reasons.append(f"P_ENS_LOW({p_ens:.2f})")
    else:
        reasons.append(f"P_ENS_MID({p_ens:.2f})")

    # Clamp score
    score = int(np.clip(score, -100, 100))

    # 7) Semáforo base según score (sin histéresis)
    base_state: str
    if score >= cfg.score_green:
        base_state = "GREEN"
    elif score >= cfg.score_yellow:
        base_state = "YELLOW"
    else:
        base_state = "RED"

    # 8) Histéresis simple (evitar parpadeo)
    next_clean_streak = clean_streak

    if base_state in ("GREEN", "YELLOW"):
        # estamos en zona “mala” → reset streak limpio
        next_clean_streak = 0
        state = base_state
    else:
        # Estado “limpio” RED → aumentamos racha
        next_clean_streak += 1

        if prev_state == "GREEN":
            # para salir de GREEN necesitamos varias ventanas RED seguidas
            if next_clean_streak >= cfg.green_release_windows:
                state = "RED"
            else:
                state = "GREEN"
        elif prev_state == "YELLOW":
            if next_clean_streak >= cfg.yellow_release_windows:
                state = "RED"
            else:
                state = "YELLOW"
        else:
            state = "RED"

    return {
        "state": state,
        "score": score,
        "reasons": reasons,
        "next_clean_streak": next_clean_streak,
    }