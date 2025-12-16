#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BLOQUE CAOS V10.2  (ESCALA -3..+3)
=================================
Objetivo:
  Medir irregularidad/caos compatible con FV/TV caótica vs ritmo organizado.

Inputs (cualquiera sirve):
  - sampen: Sample Entropy (ideal si ya lo tienes)
  - sdnn_ms: SDNN en ms (ideal si ya lo tienes)
  - rr_ms_valid: lista RR (ms) para calcular sdnn/sampen (fallback)

Outputs:
  - score_caos: [-3..+3]   (positivo = más caótico)
  - score_caos_5: [-5..+5] (debug interno opcional)
  - instability: [0..1]    (proxy simple)
  - confidence: [0..100]
  - flags
  - metrics
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional
import numpy as np


# -----------------------------
# Utils
# -----------------------------
def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _safe_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _sdnn_ms_from_rr(rr_ms: List[float]) -> Optional[float]:
    rr = np.asarray(rr_ms, dtype=float)
    rr = rr[np.isfinite(rr)]
    if rr.size < 4:
        return None
    return float(np.std(rr, ddof=1))


def _sampen_rr(rr_ms: List[float], m: int = 2) -> Optional[float]:
    """
    SampEn básico sobre RR (O(n^2)).
    Suficiente para RR cortos (n ~ 10..80). Si n<10 => None.
    """
    rr = np.asarray(rr_ms, dtype=float)
    rr = rr[np.isfinite(rr)]
    n = rr.size
    if n < 10:
        return None

    sd = float(np.std(rr, ddof=1))
    if sd <= 1e-9:
        return 0.0

    r = 0.2 * sd  # tolerancia típica

    def _phi(mm: int) -> float:
        cnt = 0
        tot = 0
        # conteo de matches (sin i==j)
        for i in range(n - mm):
            xi = rr[i : i + mm]
            for j in range(i + 1, n - mm):
                xj = rr[j : j + mm]
                if np.max(np.abs(xi - xj)) <= r:
                    cnt += 1
            tot += (n - mm - (i + 1))
        return float(cnt) / float(tot + 1e-12)

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)

    # casi sin matches => muy caótico
    if phi_m <= 1e-12 or phi_m1 <= 1e-12:
        return 2.0

    se = -np.log((phi_m1 + 1e-12) / (phi_m + 1e-12))
    return float(_clamp(se, 0.0, 2.0))


# -----------------------------
# Scoring heurístico (interno en -5..+5)
# -----------------------------
def _score5_from_sampen(sampen: float) -> float:
    """
    SampEn bajo => organizado (negativo)
    SampEn alto => caótico (positivo)
    """
    s = float(sampen)
    if s < 0.25:
        return -4.0
    if s < 0.45:
        return -2.5
    if s < 0.70:
        return -1.0
    if s < 1.00:
        return +1.0
    if s < 1.30:
        return +2.5
    return +4.0


def _score5_from_sdnn(sdnn_ms: float) -> float:
    """
    SDNN muy baja => metronómico (negativo)
    SDNN media => irregularidad (positivo)
    SDNN extrema => sospecha artefacto (penaliza suave)
    """
    s = float(sdnn_ms)
    if s < 8.0:
        return -4.0
    if s < 15.0:
        return -2.5
    if s < 30.0:
        return -0.5
    if s < 55.0:
        return +1.5
    if s < 90.0:
        return +2.5
    if s < 130.0:
        return +1.0
    return -1.0


def _score3_from_score5(score5: float) -> float:
    """
    Mapea el score interno (-5..+5) a la escala estándar del motor (-3..+3).
    """
    return float(_clamp(score5 * (3.0 / 5.0), -3.0, 3.0))


# -----------------------------
# API pública (IMPORT COMPATIBLE)
# -----------------------------
def compute_caos_block_v10(
    sampen: Optional[float] = None,
    sdnn_ms: Optional[float] = None,
    rr_ms_valid: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Firma estable para tu test:
      from dea_core.engine_v10.blocks.bloque_caos_v10 import compute_caos_block_v10 as bloque_caos_v10
    """
    flags: List[str] = []

    s_in = _safe_float(sampen)
    sd_in = _safe_float(sdnn_ms)
    rr_len = int(len(rr_ms_valid)) if rr_ms_valid is not None else 0

    # --- Fallbacks desde RR ---
    if sd_in is None and rr_ms_valid is not None:
        sd_in = _sdnn_ms_from_rr(rr_ms_valid)
        if sd_in is not None:
            flags.append("CAOS_SDNN_FROM_RR")

    if s_in is None and rr_ms_valid is not None:
        s_in = _sampen_rr(rr_ms_valid, m=2)
        if s_in is not None:
            flags.append("CAOS_SAMPEN_FROM_RR")

    # --- Si no hay inputs útiles ---
    if s_in is None and sd_in is None:
        return {
            "score_caos": 0.0,          # -3..+3
            "score_caos_5": 0.0,        # debug -5..+5
            "instability": 0.0,
            "confidence": 0.0,
            "flags": ["CAOS_NO_INPUTS"],
            "metrics": {"sampen": None, "sdnn_ms": None, "rr_len": rr_len},
        }

    # --- Scores parciales (interno) ---
    part_sampen_5 = _score5_from_sampen(s_in) if s_in is not None else None
    part_sdnn_5 = _score5_from_sdnn(sd_in) if sd_in is not None else None

    # --- Peso dinámico ---
    w_sampen = 0.65 if part_sampen_5 is not None else 0.0
    w_sdnn = 0.35 if part_sdnn_5 is not None else 0.0
    w_sum = w_sampen + w_sdnn
    if w_sum <= 1e-9:
        w_sampen, w_sdnn, w_sum = 1.0, 0.0, 1.0

    raw5 = 0.0
    if part_sampen_5 is not None:
        raw5 += w_sampen * float(part_sampen_5)
    if part_sdnn_5 is not None:
        raw5 += w_sdnn * float(part_sdnn_5)

    score5 = float(_clamp(raw5 / w_sum, -5.0, 5.0))
    score3 = _score3_from_score5(score5)

    # Instability 0..1 desde score5
    instability = float(_clamp((score5 + 5.0) / 10.0, 0.0, 1.0))

    # --- Confianza ---
    conf = 70.0
    if rr_ms_valid is not None:
        conf += _clamp(rr_len / 30.0, 0.0, 1.0) * 25.0
    else:
        conf -= 10.0

    if s_in is None:
        conf -= 20.0
        flags.append("CAOS_NO_SAMPEN")
    if sd_in is None:
        conf -= 10.0
        flags.append("CAOS_NO_SDNN")

    conf = float(_clamp(conf, 0.0, 98.0))

    # --- Flags clínicos útiles (solo informativos, no rules) ---
    if s_in is not None and s_in >= 1.2:
        flags.append("CAOS_HIGH_SAMPEN")
    if sd_in is not None and sd_in < 15.0:
        flags.append("CAOS_METRONOMIC_SDNN_LOW")
    if sd_in is not None and sd_in > 130.0:
        flags.append("CAOS_EXTREME_SDNN_POSSIBLE_ARTIFACT")

    return {
        "score_caos": float(score3),      # ✅ estándar motor -3..+3
        "score_caos_5": float(score5),    # ✅ debug interno
        "instability": float(instability),
        "confidence": float(conf),
        "flags": flags,
        "metrics": {
            "sampen": float(s_in) if s_in is not None else None,
            "sdnn_ms": float(sd_in) if sd_in is not None else None,
            "rr_len": rr_len,
            "part_sampen_5": float(part_sampen_5) if part_sampen_5 is not None else None,
            "part_sdnn_5": float(part_sdnn_5) if part_sdnn_5 is not None else None,
            "weights": {"sampen": float(w_sampen / w_sum), "sdnn": float(w_sdnn / w_sum)},
        },
    }