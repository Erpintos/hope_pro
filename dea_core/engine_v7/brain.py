#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np
import joblib
import scipy.signal
import tensorflow as tf

from dea_core.extractor_features_v7 import compute_features_v7, FEATURE_NAMES_V7


def _extract_rf_recursive(obj, depth: int = 0):
    """
    Busca un RandomForest con predict_proba dentro de diccionarios anidados.
    """
    if depth > 5:
        return None

    # Caso directo: ya es un modelo con predict_proba
    if hasattr(obj, "predict_proba"):
        return obj

    # Caso dict anidado
    if isinstance(obj, dict):
        # Claves típicas
        for key in ["rf", "model", "classifier", "estimator", "best_estimator_"]:
            if key in obj:
                m = _extract_rf_recursive(obj[key], depth + 1)
                if m is not None:
                    return m
        # Búsqueda genérica
        for v in obj.values():
            m = _extract_rf_recursive(v, depth + 1)
            if m is not None:
                return m

    return None


class PintosBrain:
    """
    Cerebro híbrido V7:
      - RF MASTER (features V7)
      - CNN RAW (2000 muestras, 8 s a 250 Hz)

    Devuelve probabilidades suavizadas temporalmente (media móvil de N ventanas).
    """

    def __init__(
        self,
        rf_path: str | Path,
        cnn_path: str | Path,
        fs: float = 250.0,
        alpha_rf: float = 0.70,
        alpha_cnn: float = 0.30,
        smooth_len: int = 3,
    ):
        self.fs = float(fs)
        self.alpha_rf = float(alpha_rf)
        self.alpha_cnn = float(alpha_cnn)

        rf_path = Path(rf_path)
        cnn_path = Path(cnn_path)

        # --- RF ---
        bundle = joblib.load(rf_path)
        rf = _extract_rf_recursive(bundle)
        if rf is None or not hasattr(rf, "predict_proba"):
            raise TypeError(f"❌ No se pudo extraer un RF válido de {rf_path}")
        self.rf = rf

        # --- CNN ---
        self.cnn = tf.keras.models.load_model(str(cnn_path))

        # --- Historial para suavizado temporal (p.ej. 3 ventanas ≈ 24 s con step 2 s) ---
        self.hist_p_rf: deque[float] = deque(maxlen=int(smooth_len))
        self.hist_p_cnn: deque[float] = deque(maxlen=int(smooth_len))

    # ------------------ PREPROCESADO ------------------

    def _resample_to_fs(self, sig: np.ndarray, fs_in: float) -> np.ndarray:
        """
        Re-muestrea a self.fs (por defecto 250 Hz) si es necesario.
        """
        sig = np.asarray(sig, dtype=np.float32).flatten()
        fs_in = float(fs_in)

        if sig.size == 0:
            return sig

        if abs(fs_in - self.fs) < 1.0:
            return sig

        new_len = int(round(len(sig) * self.fs / fs_in))
        if new_len <= 0:
            return sig

        return scipy.signal.resample(sig, new_len).astype(np.float32)

    def _prep_raw_for_cnn(self, sig_250: np.ndarray) -> np.ndarray:
        """
        Prepara ventana RAW para CNN:
          - longitud fija 8 s
          - normalización (z-score)
          - reshape a (1, T, 1)
        """
        sig_250 = np.asarray(sig_250, dtype=np.float32).flatten()
        target_len = int(8.0 * self.fs)  # 8 s

        if sig_250.size == 0:
            sig_250 = np.zeros(target_len, dtype=np.float32)
        elif len(sig_250) != target_len:
            sig_250 = scipy.signal.resample(sig_250, target_len).astype(np.float32)

        m = float(np.mean(sig_250))
        s = float(np.std(sig_250) + 1e-9)
        sig_250 = (sig_250 - m) / s

        return sig_250.reshape(1, target_len, 1).astype(np.float32)

    def _compute_features(self, sig_250: np.ndarray) -> np.ndarray:
        """
        Extrae features V7 y SANEa NaNs/inf para no romper el flujo en tests globales.
        """
        sig_250 = np.asarray(sig_250, dtype=np.float32).flatten()
        feats, _ = compute_features_v7(sig_250, self.fs)
        feats = np.asarray(feats, dtype=np.float32).flatten()

        # Dimensión esperada
        if feats.shape[0] != len(FEATURE_NAMES_V7):
            raise ValueError(
                f"Dimensión de features inesperada: {feats.shape} "
                f"(esperado {len(FEATURE_NAMES_V7)})"
            )

        # SANEADO: reemplaza NaN / ±inf por 0.0
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        return feats

    # ------------------ INFERENCIA RF/CNN ------------------

    def _rf_proba(self, feats: np.ndarray) -> float:
        """
        Probabilidad de shock del RF (clase 1).
        """
        feats = np.asarray(feats, dtype=np.float32).reshape(1, -1)

        # Silenciar logs [Parallel(n_jobs=...)] forzando verbose=0 temporalmente
        verbose_orig = getattr(self.rf, "verbose", 0)
        try:
            if verbose_orig != 0:
                self.rf.verbose = 0
            p = self.rf.predict_proba(feats)[:, 1][0]
            p = float(p)
        finally:
            try:
                self.rf.verbose = verbose_orig
            except Exception:
                pass

        # Clamp
        if not np.isfinite(p):
            p = 0.0
        return max(0.0, min(1.0, p))

    def _cnn_proba(self, raw_tensor: np.ndarray) -> float:
        """
        Probabilidad de shock de la CNN.

        Soporta:
          - Modelos de 1 sola salida (shape (1, 1))
          - Modelos multi-salida [shock_out, tipo_out]
        """
        pred = self.cnn.predict(raw_tensor, verbose=0)

        # Multi-salida → [shock, tipo]
        if isinstance(pred, (list, tuple)):
            shock_pred = pred[0]
        else:
            shock_pred = pred

        shock_pred = np.asarray(shock_pred, dtype=np.float32).reshape(-1)

        if shock_pred.size == 0 or not np.isfinite(shock_pred[0]):
            p = 0.0
        else:
            p = float(shock_pred[0])

        return max(0.0, min(1.0, p))

    def reset_history(self) -> None:
        """
        Resetea el historial de probabilidades (para nuevo episodio / nuevo paciente).
        """
        self.hist_p_rf.clear()
        self.hist_p_cnn.clear()

    # ------------------ INFERENCIA HÍBRIDA ------------------

    def infer_window(self, signal: np.ndarray, fs_in: float) -> dict:
        """
        Inferencia híbrida sobre UNA ventana de ECG.
        'signal': array 1D (cualquier longitud >= 2 s).
        'fs_in' : frecuencia de muestreo original.

        Devuelve:
          - p_rf, p_cnn, p_ens (suavizados temporalmente)
          - p_rf_raw, p_cnn_raw (instantáneos) para debug.
        """
        # 1) Normalizar a 250 Hz y preparar entradas
        sig_250 = self._resample_to_fs(signal, fs_in)

        # Si por cualquier motivo la ventana llega vacía, devolvemos todo a 0
        if sig_250.size == 0:
            p_rf_raw = 0.0
            p_cnn_raw = 0.0
        else:
            feats = self._compute_features(sig_250)
            raw_tensor = self._prep_raw_for_cnn(sig_250)

            # 2) Probabilidades crudas
            p_rf_raw = self._rf_proba(feats)
            p_cnn_raw = self._cnn_proba(raw_tensor)

        # 3) Actualizar historial
        self.hist_p_rf.append(p_rf_raw)
        self.hist_p_cnn.append(p_cnn_raw)

        # 4) Suavizado temporal (media móvil)
        p_rf_s = float(np.mean(self.hist_p_rf)) if self.hist_p_rf else 0.0
        p_cnn_s = float(np.mean(self.hist_p_cnn)) if self.hist_p_cnn else 0.0

        # 5) Fusión final usando las suavizadas
        p_ens = (self.alpha_rf * p_rf_s) + (self.alpha_cnn * p_cnn_s)

        return {
            # valores que ve el engine V8 / reglas
            "p_rf": p_rf_s,
            "p_cnn": p_cnn_s,
            "p_ens": p_ens,
            # extra para análisis offline
            "p_rf_raw": p_rf_raw,
            "p_cnn_raw": p_cnn_raw,
        }