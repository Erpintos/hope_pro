import numpy as np
from scipy.signal import welch
from scipy.stats import entropy

def extract_rhythm_features_v2(segment, fs):
    """
    Features usadas en PINTOS-RHYTHM V2.
    Orden: [rh_energy, rh_line_length, rh_zcr, rh_acf_peak, rh_spec_entropy]
    """
    sig = np.asarray(segment, dtype=float)

    # --- Preprocesado idéntico al training ---
    sig = sig - np.mean(sig)             # Centro
    m = np.max(np.abs(sig))
    if m > 0 and np.isfinite(m):         # AGC
        sig = sig / m

    # 1. Energy
    rh_energy = float(np.sum(sig**2) / (len(sig) + 1e-9))

    # 2. Line Length
    rh_line_length = float(np.sum(np.abs(np.diff(sig))))

    # 3. Zero Crossing Rate
    rh_zcr = float(((sig[:-1] * sig[1:]) < 0).sum() / (len(sig) + 1e-9))

    # 4. Autocorrelación (primer pico tras 200ms)
    n = len(sig)
    if n < 8:
        rh_acf_peak = 0.0
    else:
        f = np.fft.fft(sig, n=2 * n)
        acf = np.fft.ifft(f * np.conjugate(f))[:n].real
        acf = acf / (acf[0] + 1e-9)

        start = int(0.2 * fs)  # 200 ms
        if start < len(acf):
            rh_acf_peak = float(np.max(acf[start:]))
        else:
            rh_acf_peak = 0.0

    # 5. Entropía espectral
    f_vals, Pxx = welch(sig, fs=fs, nperseg=min(len(sig), 256))
    psd_norm = Pxx / (np.sum(Pxx) + 1e-9)
    rh_spec_entropy = float(entropy(psd_norm))

    return np.array([
        rh_energy,
        rh_line_length,
        rh_zcr,
        rh_acf_peak,
        rh_spec_entropy
    ], dtype=float)
