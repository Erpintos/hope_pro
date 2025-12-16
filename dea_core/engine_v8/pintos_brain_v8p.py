# Contenido para dea_core/engine_v8/pintos_brain_v8p.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import joblib
import scipy.signal
import tensorflow as tf

# IMPORTA EL NUEVO EXTRACTOR Y EL NUEVO PREPROCESS DE CNN
from dea_core.engine_v8.extractor_features_v8p import (
    compute_features_v8p,
    FEATURE_NAMES_V8P,
)
from dea_core.engine_v8.cnn_preprocess_v8p import prep_cnn_input_v8p

# =======================================================
#   UTILIDAD PARA EXTRAER RF DE MODELOS ANIDADOS
# =======================================================
def _extract_rf_recursive(obj, depth: int = 0):
    if depth > 5 or obj is None:
        return None
    if hasattr(obj, "predict_proba"):
        return obj
    if isinstance(obj, dict):
        for key in ["rf", "model", "classifier", "estimator", "best_estimator_"]:
            if key in obj:
                m = _extract_rf_recursive(obj[key], depth + 1)
                if m is not None:
                    return m
        for v in obj.values():
            m = _extract_rf_recursive(v, depth + 1)
            if m is not None:
                return m
    return None


# =======================================================
#   CLASE CEREBRO HÍBRIDO V8P
# =======================================================
class PintosBrainV8P:
    """
    Cerebro V8P (RF V8P + CNN V8P)
    """
    def __init__(
        self,
        rf_path: str | Path,
        cnn_path: str | Path,
        fs: float = 250.0,
        alpha_rf: float = 0.70,
        alpha_cnn: float = 0.30,
    ):
        self.fs = float(fs)
        self.alpha_rf = float(alpha_rf)
        self.alpha_cnn = float(alpha_cnn)

        rf_path = Path(rf_path)
        cnn_path = Path(cnn_path)

        # ---------- RF ----------
        bundle = joblib.load(rf_path)
        rf = _extract_rf_recursive(bundle)
        if rf is None or not hasattr(rf, "predict_proba"):
            raise TypeError(f"❌ No se pudo extraer un RF válido de {rf_path}")
        self.rf = rf

        # ---------- CNN ----------
        self.cnn = tf.keras.models.load_model(str(cnn_path))

        # Suavizado temporal 3 ventanas
        self.hist_p_rf = deque(maxlen=3)
        self.hist_p_cnn = deque(maxlen=3)

    # =======================================================
    #   PREPROCESADO
    # =======================================================
    def _resample_to_fs(self, sig: np.ndarray, fs_in: float) -> np.ndarray:
        sig = np.asarray(sig, dtype=np.float32).flatten()
        fs_in = float(fs_in)
        if sig.size == 0 or abs(fs_in - self.fs) < 1.0:
            return sig
        new_len = int(round(len(sig) * self.fs / fs_in))
        if new_len <= 0:
            return sig
        return scipy.signal.resample(sig, new_len).astype(np.float32)

    def _prep_raw_for_cnn(self, sig_250: np.ndarray) -> np.ndarray:
        return prep_cnn_input_v8p(sig_250, fs=self.fs)

    def _compute_features(self, sig_250: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """ Llama al extractor V8P que devuelve features + dbg """
        sig_250 = np.asarray(sig_250, dtype=np.float32).flatten()
        
        # ASUMIENDO que compute_features_v8p devuelve feats Y un dict de debug
        feats, dbg = compute_features_v8p(sig_250, self.fs)
        
        feats = np.asarray(feats, dtype=np.float32).flatten()
        if not np.all(np.isfinite(feats)):
             raise ValueError("Features V8P contienen NaNs/inf.")

        return feats, dbg

    # =======================================================
    #   PROBABILIDADES RF / CNN
    # =======================================================
    def _rf_proba(self, feats: np.ndarray) -> float:
        feats = feats.reshape(1, -1)
        # Asumiendo que el modelo está bien cargado y sin warnings
        p = float(self.rf.predict_proba(feats)[:, 1][0])
        return max(0.0, min(1.0, p))

    def _cnn_proba(self, raw_tensor: np.ndarray) -> float:
        pred = self.cnn.predict(raw_tensor, verbose=0)
        if isinstance(pred, (list, tuple)):
            shock_pred = pred[0]
        else:
            shock_pred = pred
        shock_pred = np.asarray(shock_pred, dtype=np.float32).reshape(-1)
        if shock_pred.size == 0 or not np.isfinite(shock_pred[0]):
            return 0.0
        p = float(shock_pred[0])
        return max(0.0, min(1.0, p))

    # =======================================================
    #   INFERENCIA COMPLETA
    # =======================================================
    def infer_window(self, signal: np.ndarray, fs_in: float) -> Dict[str, Any]:
        """
        Inferencia híbrida V8P sobre una ventana de ECG.
        """
        # 1) Normalizar a 250 Hz
        sig_250 = self._resample_to_fs(signal, fs_in)

        # 2) Features + raw tensor
        feats, dbg_feats = self._compute_features(sig_250)
        raw_tensor = self._prep_raw_for_cnn(sig_250)

        # 3) Probabilidades crudas
        p_rf_raw = self._rf_proba(feats)
        p_cnn_raw = self._cnn_proba(raw_tensor)

        # 4) Historial temporal
        self.hist_p_rf.append(p_rf_raw)
        self.hist_p_cnn.append(p_cnn_raw)

        p_rf_s = float(np.mean(self.hist_p_rf))
        p_cnn_s = float(np.mean(self.hist_p_cnn))

        # 5) Fusión híbrida
        p_ens = (self.alpha_rf * p_rf_s) + (self.alpha_cnn * p_cnn_s)
        
        # 6) Merge debug info
        result = {
            "p_rf": p_rf_s,
            "p_cnn": p_cnn_s,
            "p_ens": p_ens,
        }
        result.update(dbg_feats) # Añade aquí DF, Entropía, etc. calculados en el extractor
        return result