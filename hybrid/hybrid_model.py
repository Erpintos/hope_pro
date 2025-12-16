# hybrid/hybrid_model.py
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn

from cnn.tiny_shock_cnn import TinyShockCNN


class HybridShockModel:
    """
    Híbrido:
      - RandomForest (obligatorio)
      - XGBoost (opcional)
      - TinyShockCNN (opcional)

    Combina:
      p = alpha * p_rf + beta * p_xgb + gamma * p_cnn
    (re-normalizado si alpha+beta+gamma != 1).
    """

    def __init__(
        self,
        rf_model,
        xgb_model=None,
        cnn_model=None,
        device="cpu",
        alpha=0.6,
        beta=0.2,
        gamma=0.2,
    ):
        self.rf = rf_model
        self.xgb = xgb_model
        self.device = torch.device(device)

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)

        # Normalizar pesos a suma 1.0
        w_sum = self.alpha + self.beta + self.gamma
        if w_sum <= 0:
            raise ValueError("La suma de pesos (alpha+beta+gamma) debe ser > 0.")

        self.alpha /= w_sum
        self.beta /= w_sum
        self.gamma /= w_sum

        # CNN
        self.cnn = None
        self.cnn_input_length = None

        if cnn_model is not None:
            self.cnn = TinyShockCNN(input_channels=1).to(self.device)
            self.cnn.load_state_dict(cnn_model)
            self.cnn.eval()

    # ----------------------------------------
    # Factories
    # ----------------------------------------
    @classmethod
    def from_files(
        cls,
        rf_path,
        cnn_path=None,
        xgb_path=None,
        alpha=0.6,
        beta=0.2,
        gamma=0.2,
        device="cpu",
    ):
        rf_model = joblib.load(rf_path)

        xgb_model = None
        if xgb_path is not None and Path(xgb_path).exists():
            xgb_model = joblib.load(xgb_path)

        cnn_state = None
        if cnn_path is not None and Path(cnn_path).exists():
            cnn_state = torch.load(cnn_path, map_location=device)

        return cls(
            rf_model=rf_model,
            xgb_model=xgb_model,
            cnn_model=cnn_state,
            device=device,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )

    # ----------------------------------------
    # Helpers internos
    # ----------------------------------------
    def _predict_rf(self, X):
        """
        X: np.ndarray shape (N, F)
        Devuelve p_rf: (N,)
        """
        proba = self.rf.predict_proba(X)[:, 1]
        return proba

    def _predict_xgb(self, X):
        if self.xgb is None:
            return None
        proba = self.xgb.predict_proba(X)[:, 1]
        return proba

    def _predict_cnn(self, segment_mv):
        """
        segment_mv: np.ndarray shape (L,) o (1,L)
        Devuelve p_cnn escalar (float).
        """
        if self.cnn is None:
            return None

        sig = np.asarray(segment_mv, dtype=np.float32)
        if sig.ndim == 2 and sig.shape[0] == 1:
            sig = sig[0]

        # Normalización amplitud
        max_abs = np.max(np.abs(sig)) + 1e-9
        sig = sig / max_abs

        x = torch.from_numpy(sig).unsqueeze(0).unsqueeze(0)  # (1,1,L)
        x = x.to(self.device)

        with torch.no_grad():
            logits = self.cnn(x)            # (1,1) logits
            probs = torch.sigmoid(logits)   # (1,1)
            p = float(probs.squeeze().cpu().item())

        return p

    # ----------------------------------------
    # Interfaz pública
    # ----------------------------------------
    def predict_proba(self, X, segment_mv=None):
        """
        X: np.ndarray shape (N,F)  -> features para RF / XGB
        segment_mv: np.ndarray 8s de ECG para CNN (si se usa).

        Devuelve:
          - probs: np.ndarray shape (N,)  con p_shock combinada.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        N = X.shape[0]

        p_rf = self._predict_rf(X)
        p_xgb = self._predict_xgb(X)
        p_cnn = None

        if segment_mv is not None and self.cnn is not None:
            p_c = self._predict_cnn(segment_mv)
            p_cnn = np.full(N, p_c, dtype=float)

        # Combinar
        p_final = np.zeros_like(p_rf, dtype=float)

        # RF siempre entra
        p_final += self.alpha * p_rf

        if p_xgb is not None and self.beta > 0:
            p_final += self.beta * p_xgb

        if p_cnn is not None and self.gamma > 0:
            p_final += self.gamma * p_cnn

        return p_final

    def predict_shock(self, X, segment_mv=None, thr=0.5):
        """
        Devuelve etiquetas 0/1 usando umbral thr.
        """
        p = self.predict_proba(X, segment_mv=segment_mv)
        return (p >= thr).astype(int)