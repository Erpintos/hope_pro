#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple

from pathlib import Path
import numpy as np
import scipy.signal

from dea_core.engine_v8.pintos_brain_v8p import PintosBrainV8P
from dea_core.engine_v8.rules_v8p import V8State, v8_step


# ----------------------------------------------------
# QRS ESTIMATE (VERSIÓN SIMPLE PARA V8P)
# ----------------------------------------------------

def _simple_qrs_width_ms(sig_250: np.ndarray, fs: float) -> float:
    """
    Estimador rápido de anchura QRS en ms.
    - Filtra 5–20 Hz
    - Busca el pico máximo
    - Mide anchura a mitad de amplitud
    """
    sig_250 = np.asarray(sig_250, dtype=np.float32).flatten()
    fs = float(fs)

    if sig_250.size < int(0.4 * fs):
        return 0.0

    try:
        sos = scipy.signal.butter(2, [5.0, 20.0], btype="bandpass", fs=fs, output="sos")
        filt = scipy.signal.sosfilt(sos, sig_250)

        margin = int(0.1 * fs)
        if len(filt) <= 2 * margin:
            return 0.0

        win = filt[margin:-margin]
        peak_idx_rel = int(np.argmax(np.abs(win)))
        peak_idx = margin + peak_idx_rel
        peak_val = float(np.abs(filt[peak_idx]))

        if peak_val < 1e-3:
            return 0.0

        half = 0.5 * peak_val
        L = peak_idx
        R = peak_idx

        while L > 0 and np.abs(filt[L]) > half:
            L -= 1
        while R < len(filt) - 1 and np.abs(filt[R]) > half:
            R += 1

        width_sec = (R - L) / fs
        # factor 1.8 heredado de los tests previos
        return float(width_sec * 1000.0 * 1.8)
    except Exception:
        return 0.0


# ----------------------------------------------------
# CORE V8P
# ----------------------------------------------------

@dataclass
class PintosCoreV8P:
    """
    Orquestador de:
      - PintosBrainV8P (RF + CNN)
      - Reglas V8P (v8_step)
      - Estado V8State (histéresis / memoria corta)

    Uso típico:
        brain = PintosBrainV8P(rf_path=..., cnn_path=...)
        core  = PintosCoreV8P(brain)
        dec, dbg = core.step(ecg_segment, fs_in)
    """
    brain: PintosBrainV8P
    fs_target: float = 250.0

    def __post_init__(self):
        self.state = V8State()

    # ------------ API --------------

    def reset(self) -> None:
        """Reinicia histéresis y suavizado del cerebro."""
        self.state = V8State()
        self.brain.hist_p_rf.clear()
        self.brain.hist_p_cnn.clear()

    def step(self, ecg_segment: np.ndarray, fs_in: float) -> Tuple[str, Dict[str, Any]]:
        """
        Procesa UNA ventana de ECG.

        ecg_segment : señal cruda (1D)
        fs_in       : frecuencia de muestreo original

        Devuelve:
          decision : "SHOCK_ADVISED" / "NO_SHOCK"
          dbg      : dict con todo el detalle (probs, score, qrs, etc.)
        """
        # --- 1) Inferencia híbrida (RF + CNN) ---
        probs = self.brain.infer_window(ecg_segment, fs_in)

        # --- 2) Re-muestreo a fs_target para las reglas ---
        sig_250 = self.brain._resample_to_fs(ecg_segment, fs_in)

        # --- 3) QRS (versión simple) ---
        qrs_ms = _simple_qrs_width_ms(sig_250, self.fs_target)

        # --- 4) Reglas clínicas V8P ---
        decision, self.state, dbg = v8_step(
            ecg_250=sig_250,
            fs=self.fs_target,
            probs=probs,
            state=self.state,
            qrs_ms=qrs_ms,
        )

        return decision, dbg