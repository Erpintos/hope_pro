# dea_core/shock_features.py

import numpy as np
from scipy.signal import welch

def extract_shock_features(sig, fs):
    """
    Features industriales para clasificación VF/VT:
    - AGC aplicado antes de FFT
    - Energías espectrales clave
    """

    sig = np.asarray(sig, dtype=float)
    # --- AGC ---
    maxv = np.max(np.abs(sig)) + 1e-9
    sig_norm = sig / maxv

    # --- PSD ---
    freqs, Pxx = welch(sig_norm, fs=fs, nperseg=min(1024, len(sig_norm)))

    def band(b):
        m = (freqs >= b[0]) & (freqs <= b[1])
        if not np.any(m):
            return 0.0
        return float(np.trapz(Pxx[m], freqs[m]))

        total = band((1, 30))
        vf = band((3, 9))
        vt = band((2, 4))
        low = band((1, 3))
        high = band((10, 20))

    return np.array([
        float(len(sig) / fs),  # duración
        float(np.mean(sig_norm ** 2)),  # energía RMS normalizada
        vf / (total + 1e-9),
        vt / (total + 1e-9),
        low / (total + 1e-9),
        high / (total + 1e-9)
    ], dtype=float)