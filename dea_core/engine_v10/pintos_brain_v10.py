#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
pintos_brain_v10.py
-------------------
Cerebro híbrido V10 = RF (28 features V7) + CNN v10 (mix 60/40).

- RF:
    * Modelo:  train/rf_shock_dataset/rf_shock_model_70_30.joblib
    * Scaler:  train/rf_shock_dataset/scaler_rf_shock.joblib
    * Features: extractor_features_v7 (28 features)

- CNN:
    * Modelo:  train/models/pintos_shock_v10_cnn_mix_60_40.keras
    * Entrada: (1, 2000, 1), 8 s a 250 Hz, z-score

Devuelve:
    infer_window(...) -> dict con:
        p_rf, p_cnn, p_ens, p_rf_raw, p_cnn_raw
        (y debug extra del extractor V7)
"""

from collections import deque
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import scipy.signal
import joblib
import tensorflow as tf

# ---------------------------------------------------------
# IMPORTAR EXTRACTOR V7 (28 FEATURES)
# ---------------------------------------------------------
try:
    # Ruta habitual si dea_core es paquete
    from dea_core.extractor_features_v7 import compute_features_v7, FEATURE_NAMES_V7
except ImportError:
    # Fallback para scripts sueltos
    from extractor_features_v7 import compute_features_v7, FEATURE_NAMES_V7


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def _extract_rf_recursive(obj, depth: int = 0):
    """
    Busca recursivamente un RandomForest con predict_proba dentro de un bundle.
    Uso idéntico a lo que ya hiciste para V8P.
    """
    if depth > 5 or obj is None:
        return None
    if hasattr(obj, "predict_proba"):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            m = _extract_rf_recursive(v, depth + 1)
            if m is not None:
                return m
    return None


def _compute_basic_spectral_metrics(sig: np.ndarray, fs: float) -> Dict[str, float]:
    """
    Métricas espectrales básicas (como en test_cnn_rf_bigtest_v10.py):

      - df_hz          : frecuencia dominante (Hz)
      - spec_power_4_10: proporción de potencia en [4–10] Hz
      - amp_ptp_mv     : pico a pico aproximado en mV
    """
    x = np.asarray(sig, dtype=np.float32)
    x = x - np.mean(x)

    n = len(x)
    if n < 10 or fs <= 0:
        return {
            "df_hz": 0.0,
            "spec_power_4_10": 0.0,
            "amp_ptp_mv": 0.0,
        }

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_vals = np.fft.rfft(x)
    power = np.abs(fft_vals) ** 2

    idx_max = int(np.argmax(power))
    df_hz = float(freqs[idx_max])

    total_power = float(np.sum(power) + 1e-12)
    band_mask = (freqs >= 4.0) & (freqs <= 10.0)
    band_power = float(np.sum(power[band_mask]))
    spec_power_4_10 = band_power / total_power

    amp_ptp_mv = float((np.max(x) - np.min(x)) * 1000.0)

    return {
        "df_hz": df_hz,
        "spec_power_4_10": spec_power_4_10,
        "amp_ptp_mv": amp_ptp_mv,
    }


# ---------------------------------------------------------
# PINTOS BRAIN V10
# ---------------------------------------------------------

class PintosBrainV10:
    """
    Cerebro híbrido V10 (RF 28F + CNN v10).

    Parámetros:
        rf_path    : ruta al .joblib del RF 70/30 entrenado con 28 features V7
        scaler_path: ruta al scaler_rf_shock.joblib
        cnn_path   : ruta al modelo Keras pintos_shock_v10_cnn_mix_60_40.keras
        fs         : frecuencia objetivo (250 Hz)
        alpha_rf   : peso RF  en fusión (por defecto 0.70)
        alpha_cnn  : peso CNN en fusión (por defecto 0.30)
    """

    def __init__(
        self,
        rf_path: str | Path,
        scaler_path: str | Path,
        cnn_path: str | Path,
        fs: float = 250.0,
        alpha_rf: float = 0.70,
        alpha_cnn: float = 0.30,
    ):
        self.fs = float(fs)
        self.alpha_rf = float(alpha_rf)
        self.alpha_cnn = float(alpha_cnn)

        rf_path = Path(rf_path)
        scaler_path = Path(scaler_path)
        cnn_path = Path(cnn_path)

        # --------- RF + SCALER ---------
        bundle = joblib.load(rf_path)
        rf = _extract_rf_recursive(bundle)
        if rf is None or not hasattr(rf, "predict_proba"):
            raise TypeError(f"❌ No se pudo extraer un RF válido de {rf_path}")
        self.rf = rf

        self.scaler = joblib.load(scaler_path)
        if getattr(self.rf, "n_features_in_", None) is not None:
            if self.rf.n_features_in_ != len(FEATURE_NAMES_V7):
                print(
                    f"⚠️ RF espera {self.rf.n_features_in_} features, "
                    f"pero V7 define {len(FEATURE_NAMES_V7)}."
                )

        # --------- CNN V10 ---------
        self.cnn = tf.keras.models.load_model(str(cnn_path))

        # Histéresis / suavizado (3 ventanas)
        self.hist_p_rf = deque(maxlen=3)
        self.hist_p_cnn = deque(maxlen=3)

    # =====================================================
    #   PREPROCESADO
    # =====================================================

    def _resample_to_fs(self, sig: np.ndarray, fs_in: float) -> np.ndarray:
        """
        Re-muestrea cualquier señal a self.fs (por defecto 250 Hz).
        """
        sig = np.asarray(sig, dtype=np.float32).flatten()
        fs_in = float(fs_in)

        if sig.size == 0:
            return sig

        if abs(fs_in - self.fs) < 1e-3:
            return sig

        new_len = int(round(len(sig) * self.fs / fs_in))
        if new_len <= 0:
            return sig

        return scipy.signal.resample(sig, new_len).astype(np.float32)

    def _prep_raw_for_cnn(self, sig_250: np.ndarray) -> np.ndarray:
        """
        Prepara la ventana cruda para la CNN v10:

          - 8 s → 2000 muestras a 250 Hz
          - z-score
          - reshape (1, 2000, 1)
        """
        x = np.asarray(sig_250, dtype=np.float32).flatten()
        target_len = int(8.0 * self.fs)  # 2000

        if x.size != target_len:
            x = scipy.signal.resample(x, target_len).astype(np.float32)

        m = float(np.mean(x))
        s = float(np.std(x) + 1e-9)
        x = (x - m) / s

        return x.reshape(1, target_len, 1).astype(np.float32)

    def _compute_features(self, sig_250: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Extrae las 28 features V7 sobre señal a 250 Hz.
        """
        x = np.asarray(sig_250, dtype=np.float32).flatten()
        feats, dbg = compute_features_v7(x, self.fs)

        if feats is None:
            raise ValueError("compute_features_v7 devolvió None.")

        feats = np.asarray(feats, dtype=np.float32).flatten()
        if feats.shape[0] != len(FEATURE_NAMES_V7):
            raise ValueError(
                f"Features V7 de tamaño {feats.shape[0]}, esperado {len(FEATURE_NAMES_V7)}."
            )

        if not np.all(np.isfinite(feats)):
            raise ValueError("Features V7 contienen NaNs/inf.")

        if not isinstance(dbg, dict):
            dbg = {}

        return feats, dbg

    # =====================================================
    #   PROBABILIDADES RF / CNN
    # =====================================================

    def _rf_proba(self, feats: np.ndarray) -> float:
        """
        Devuelve probabilidad RF de SHOCK (clase 1) en [0,1].
        """
        feats = np.asarray(feats, dtype=np.float32).reshape(1, -1)
        feats_scaled = self.scaler.transform(feats)

        probas_rf = self.rf.predict_proba(feats_scaled)[0]
        classes = list(self.rf.classes_)

        if len(classes) == 2 and 1 in classes:
            idx1 = classes.index(1)
            p = float(probas_rf[idx1])
        elif len(classes) == 1:
            p = 1.0 if classes[0] == 1 else 0.0
        else:
            p = float(probas_rf[-1])

        return max(0.0, min(1.0, p))

    def _cnn_proba(self, raw_tensor: np.ndarray) -> float:
        """
        Devuelve probabilidad CNN de SHOCK en [0,1].

        Maneja tanto modelos:
          - multi-salida [shock, tipo]
          - salida única (N,1)
        """
        pred = self.cnn.predict(raw_tensor, verbose=0)

        if isinstance(pred, (list, tuple)):
            # Caso multi-output: [shock, tipo]
            shock_pred = pred[0]
            shock_pred = np.asarray(shock_pred, dtype=np.float32).reshape(-1)
            p = float(shock_pred[0]) if shock_pred.size > 0 else 0.0
        else:
            arr = np.asarray(pred, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] == 1:
                p = float(arr[0, 0])
            elif arr.ndim == 2 and arr.shape[1] > 1:
                # Por si alguna vez la salida se codifica como [p_no, p_yes] o similar
                p = float(arr[0, -1])
            else:
                p = float(arr.flatten()[0])

        # Clampear por si acaso
        return max(0.0, min(1.0, p))

    # =====================================================
    #   INFERENCIA COMPLETA
    # =====================================================

    def infer_window(self, signal: np.ndarray, fs_in: float) -> Dict[str, Any]:
        """
        Inferencia híbrida V10 sobre UNA ventana de ECG cruda.

        Entradas:
            signal : 1D, frecuencia fs_in
            fs_in  : Hz de la señal original

        Salida:
            dict con:
                p_rf, p_cnn, p_ens,
                p_rf_raw, p_cnn_raw,
                df_hz, spec_power_4_10, amp_ptp_mv,
                + cualquier debug del extractor V7.
        """
        # 1) Normalizar a 250 Hz
        sig_250 = self._resample_to_fs(signal, fs_in)

        # 2) Features + raw CNN
        feats, dbg_feats = self._compute_features(sig_250)
        raw_tensor = self._prep_raw_for_cnn(sig_250)

        # 3) Probabilidades crudas
        p_rf_raw = self._rf_proba(feats)
        p_cnn_raw = self._cnn_proba(raw_tensor)

        # 4) Historial (suavizado)
        self.hist_p_rf.append(p_rf_raw)
        self.hist_p_cnn.append(p_cnn_raw)

        p_rf_s = float(np.mean(self.hist_p_rf))
        p_cnn_s = float(np.mean(self.hist_p_cnn))

        # 5) Fusión híbrida
        p_ens = self.alpha_rf * p_rf_s + self.alpha_cnn * p_cnn_s

        # 6) Métricas espectrales básicas (para reglas V10)
        spec_dbg = _compute_basic_spectral_metrics(sig_250, self.fs)

        # 7) Merge debug
        out: Dict[str, Any] = {
            "p_rf": p_rf_s,
            "p_cnn": p_cnn_s,
            "p_ens": float(p_ens),
            "p_rf_raw": float(p_rf_raw),
            "p_cnn_raw": float(p_cnn_raw),
        }
        out.update(spec_dbg)
        out.update(dbg_feats)

        return out