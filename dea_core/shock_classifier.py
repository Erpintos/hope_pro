# dea_core/shock_classifier.py

import numpy as np
from scipy.signal import welch
from .shock_features import extract_shock_features

class ShockClassifier:
    """
    Clasificador industrial:
    - AGC
    - Energía espectral
    - IA (cuando la integremos)
    """

    def __init__(self, model=None, thr_ia=0.50):
        self.model = model
        self.thr_ia = thr_ia

    # ------------------------------------------------------------
    def _agc(self, s):
        m = np.max(np.abs(s)) + 1e-9
        return s / m

    # ------------------------------------------------------------
    def _vf_signature(self, s, fs):
        freqs, Pxx = welch(s, fs=fs, nperseg=min(1024, len(s)))
        mask_vf = (freqs >= 3) & (freqs <= 9)
        mask_total = (freqs >= 1) & (freqs <= 30)

        e_vf = np.trapz(Pxx[mask_vf], freqs[mask_vf])
        e_total = np.trapz(Pxx[mask_total], freqs[mask_total])

        if e_total == 0:
            return 0.0

        return e_vf / e_total

    # ------------------------------------------------------------
    def predict_window(self, window, fs):
        """
        Devuelve True = SHOCK, False = NO_SHOCK
        """

        # 1) AGC
        w = self._agc(window)

        # 2) IA (si hay modelo)
        if self.model is not None:
            feats = extract_shock_features(w, fs).reshape(1, -1)
            ia_p = self.model.predict_proba(feats)[0, 1]
            ia_decision = ia_p >= self.thr_ia
        else:
            ia_decision = True  # modo físico puro

        if not ia_decision:
            return False

        # 3) Filtro físico espectral
        vf_ratio = self._vf_signature(w, fs)

        # Reglas industriales típicas:
        return vf_ratio >= 0.30