import numpy as np
from scipy.signal import welch

def extract_rhythm_features_v2(sig, fs):
    sig = np.asarray(sig, float)

    # Normalizar
    m = np.max(np.abs(sig)) + 1e-9
    sig = sig / m

    # --------- 1. Zero Crossing Rate ---------
    zcr = ((sig[:-1] * sig[1:]) < 0).mean()

    # --------- 2. Teager Kaiser Energy ---------
    tkeo = sig[1:-1]**2 - sig[0:-2] * sig[2:]
    tkeo_mean = float(np.mean(np.abs(tkeo)))
    tkeo_std = float(np.std(tkeo))

    # --------- 3. Autocorrelación ---------
    corr = np.correlate(sig, sig, mode='full')
    corr = corr[corr.size//2:]  # keep positive lags only
    corr /= corr[0] + 1e-9

    # pico secundario (excluyendo lag=0)
    acf_peak_lag = int(np.argmax(corr[5:200]) + 5)
    acf_peak_power = float(corr[acf_peak_lag])

    # entropía de la autocorrelación
    p = corr[:200]
    p = np.abs(p) / (np.sum(np.abs(p)) + 1e-9)
    acf_entropy = float(-np.sum(p * np.log(p + 1e-9)))

    # --------- 4. Espectro Welch  ---------
    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, len(sig)))
    Psum = np.sum(Pxx) + 1e-12

    # ratios clásicos
    def band(a, b):
        m = (f >= a) & (f <= b)
        return np.sum(Pxx[m]) / Psum

    vf_ratio = band(3, 9)
    vt_ratio = band(2, 4)
    low_ratio = band(1, 3)
    hf_ratio = band(10, 20)

    # --------- 5. Spectral Crest Factor ---------
    crest = float(np.max(Pxx) / Psum)

    # --------- 6. Spectral Entropy  -------------
    Pnorm = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = float(-np.sum(Pnorm * np.log(Pnorm + 1e-12)))

    return [
        zcr,
        tkeo_mean,
        tkeo_std,
        acf_peak_lag,
        acf_peak_power,
        acf_entropy,
        vf_ratio,
        vt_ratio,
        low_ratio,
        hf_ratio,
        crest,
        spec_entropy,
    ]