# dea_core/shock_features_v4.py

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew


def _safe_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    m = np.max(np.abs(x))
    if m == 0 or not np.isfinite(m):
        return x * 0.0
    return x / m


def extract_shock_features_v4(segment, fs: float) -> np.ndarray:
    """
    Extractor V4 (20 features) para shock/no-shock.

    Dimensiones cubiertas:
      - Visual/tiempo (amp, RMS, slope, cruces de cero...)
      - Morfología (pendiente, rugosidad)
      - Matemática/espectral (bandas, entropía, DF, flatness...)
      - Hooks 'CNN/espectrograma' via features espectrales extra ricos

    Parámetros
    ----------
    segment : array-like
        Ventana ECG en mV.
    fs : float
        Frecuencia de muestreo (Hz).

    Returns
    -------
    feat : np.ndarray shape (20,)
    """
    seg = np.asarray(segment, dtype=float).flatten()

    # Si la ventana es demasiado pequeña, devolver todo ceros
    if seg.size < 16 or not np.all(np.isfinite(seg)):
        return np.zeros(20, dtype=float)

    # Centrado
    seg = seg - np.mean(seg)

    # ----------------------------
    # 1) FEATURES TIEMPO / VISUALES
    # ----------------------------
    amp_pp = float(np.ptp(seg))                        # 0
    rms = float(np.sqrt(np.mean(seg**2)))              # 1
    std = float(np.std(seg))                           # 2

    # kurtosis / skew seguros
    try:
        krt = float(kurtosis(seg, fisher=True, bias=False))   # 3
    except Exception:
        krt = 0.0

    try:
        skw = float(skew(seg, bias=False))                  # 4
    except Exception:
        skw = 0.0

    # Derivadas: pendiente / rugosidad
    dseg = np.diff(seg)
    if dseg.size == 0:
        dseg = np.zeros(1, dtype=float)

    slope_rms = float(np.sqrt(np.mean(dseg**2)))      # 5
    slope_max = float(np.max(np.abs(dseg)))           # 6

    # Cruces de cero (rugosidad / irregularidad)
    signs = np.sign(seg)
    zero_cross = float(np.mean(np.abs(np.diff(signs)) > 0))   # 7

    # Envolvente de RMS local (0.5 s ventanas)
    win_env = max(int(fs * 0.5), 4)
    if seg.size >= win_env:
        env = []
        for i in range(0, seg.size - win_env + 1, win_env):
            chunk = seg[i:i + win_env]
            env.append(np.sqrt(np.mean(chunk**2)))
        env = np.asarray(env, dtype=float)
        env_mean = float(np.mean(env)) if env.size > 0 else 0.0
        env_std = float(np.std(env)) if env.size > 0 else 0.0
    else:
        env_mean = rms
        env_std = 0.0

    env_cv = float(env_std / (env_mean + 1e-8))       # 8

    # ----------------------------
    # 2) FEATURES ESPECTRALES / MATEMÁTICOS
    # ----------------------------
    seg_n = _safe_norm(seg)

    # Welch en 1–30 Hz (para shock)
    f, Pxx = welch(
        seg_n,
        fs=float(fs),
        nperseg=min(1024, len(seg_n)),
        noverlap=None
    )

    # Evitar problemas numéricos
    Pxx = np.asarray(Pxx, dtype=float)
    Pxx[Pxx < 0] = 0.0

    def band_power(fmin, fmax):
        msk = (f >= fmin) & (f <= fmax)
        if not np.any(msk):
            return 0.0
        return float(np.trapz(Pxx[msk], f[msk]))

    # Banda global 1–30 Hz
    p_total = band_power(1.0, 30.0)
    if p_total <= 0 or not np.isfinite(p_total):
        p_total = 1e-12

    # Bandas principales (estas se usan para FV/VT, SVT, etc.)
    p_1_3 = band_power(1.0, 3.0)
    p_3_9 = band_power(3.0, 9.0)      # FV típica
    p_2_4 = band_power(2.0, 4.0)      # VT típica
    p_9_20 = band_power(9.0, 20.0)

    ratio_1_3 = float(p_1_3 / p_total)   # 9
    ratio_3_9 = float(p_3_9 / p_total)   # 10
    ratio_2_4 = float(p_2_4 / p_total)   # 11
    ratio_9_20 = float(p_9_20 / p_total) # 12

    # DF dominante en 1–30 Hz
    msk_main = (f >= 1.0) & (f <= 30.0)
    if np.any(msk_main):
        idx_max = np.argmax(Pxx[msk_main])
        df = float(f[msk_main][idx_max])          # 13
    else:
        df = 0.0

    # Entropía espectral normalizada
    P_main = Pxx[msk_main] if np.any(msk_main) else Pxx
    if P_main.size == 0:
        spec_entropy = 0.0
    else:
        p_norm = P_main / (np.sum(P_main) + 1e-12)
        p_norm = np.clip(p_norm, 1e-12, 1.0)
        spec_entropy = float(
            -np.sum(p_norm * np.log(p_norm)) / np.log(len(p_norm))
        )                                   # 14

    # Flatness (spectral flatness measure)
    if P_main.size == 0:
        flatness = 0.0
    else:
        geo_mean = np.exp(np.mean(np.log(P_main + 1e-12)))
        arith_mean = np.mean(P_main + 1e-12)
        flatness = float(geo_mean / arith_mean)  # 15

    # Centroid (frecuencia media ponderada)
    if np.any(msk_main) and np.sum(P_main) > 0:
        centroid = float(np.sum(f[msk_main] * P_main) / np.sum(P_main))  # 16
    else:
        centroid = 0.0

    # Pico relativo (prominencia)
    if P_main.size == 0:
        peak_rel = 0.0
    else:
        peak_rel = float(np.max(P_main) / (np.mean(P_main) + 1e-12))      # 17

    # "Textura" espectral (std de log-energía)
    if P_main.size == 0:
        tex = 0.0
    else:
        tex = float(np.std(np.log(P_main + 1e-12)))                       # 18

    # Hook CNN/espectrograma:
    # Aquí dejamos un feature genérico que captura "complejidad"
    # global de la ventana, pensado para alinearse con la futura CNN.
    complexity = float(
        (spec_entropy + flatness + tex) / 3.0
    )                                                                     # 19

    # Vector final (20)
    feat = np.array(
        [
            amp_pp,        # 0
            rms,           # 1
            std,           # 2
            krt,           # 3
            skw,           # 4
            slope_rms,     # 5
            slope_max,     # 6
            zero_cross,    # 7
            env_cv,        # 8

            ratio_1_3,     # 9
            ratio_3_9,     # 10
            ratio_2_4,     # 11
            ratio_9_20,    # 12
            df,            # 13
            spec_entropy,  # 14
            flatness,      # 15
            centroid,      # 16
            peak_rel,      # 17
            tex,           # 18
            complexity,    # 19
        ],
        dtype=float,
    )

    return feat