# ==============================================================================
# 0. HELPERS GLOBALES
# ==============================================================================

def _ensure_1d(x: Any) -> np.ndarray:
    """Convierte entrada a np.ndarray 1D float32."""
    if x is None:
        return np.array([], dtype=np.float32)
    return np.asarray(x, dtype=np.float32).ravel()


def _validate_fs(fs: float) -> bool:
    """Valida frecuencia de muestreo."""
    return fs > 0 and fs <= 10000.0

def _empty_noise_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "noise_index": 0.0,
        "hf_ratio": 0.0,
        "lf_ratio": 0.0,
        "spectral_flatness": 1.0,
        "van_index": 0.0,
        "category": "UNKNOWN",
        "is_valid": False,
        "flags": flags,
    }

def _bandpass_filter(x: np.ndarray, fs: float,
                     low: float, high: float,
                     order: int = 4) -> np.ndarray:
    """Filtro pasa-banda Butterworth con protección de parámetros."""
    if x.size == 0 or fs <= 0:
        return x
    try:
        nyq = 0.5 * fs
        low_n = max(low / nyq, 1e-4)
        high_n = min(high / nyq, 0.999)
        if low_n >= high_n:
            return x
        b, a = butter(order, [low_n, high_n], btype="band")
        return filtfilt(b, a, x)
    except Exception:
        return x

def _energy_envelope(w: np.ndarray, fs: float, win_ms: float = 120.0) -> np.ndarray:
    """
    Envolvente de energía tipo Pan-Tompkins:
      - Banda QRS 5–20 Hz
      - Derivada
      - Cuadrado
      - Integración móvil

    Devuelve una señal suave con una "montaña" por QRS.
    """
    w = _ensure_1d(w)
    if not _validate_fs(fs) or w.size < int(1.0 * fs):
        return np.zeros_like(w, dtype=np.float32)

    # 1) Filtro pasa-banda QRS
    w_f = _bandpass_filter(w, fs, 5.0, 20.0, order=2)

    # 2) Derivada
    y1 = np.diff(w_f, prepend=w_f[0])

    # 3) Cuadrado
    y2 = y1 * y1

    # 4) Integración móvil
    win_samples = max(1, int((win_ms / 1000.0) * fs))
    kernel = np.ones(win_samples, dtype=np.float32) / float(win_samples)
    env = np.convolve(y2, kernel, mode="same")

    return env.astype(np.float32)

def _bandpass_qrs(signal: np.ndarray, fs: float,
                  lowcut: float = 5.0, highcut: float = 15.0) -> np.ndarray:
    """Filtro pasa-banda simple para resaltar QRS."""
    return _bandpass_filter(signal, fs, lowcut, highcut, order=2)


def _compute_psd_welch(x: np.ndarray, fs: float,
                       nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """PSD robusta (Welch) con fallback a FFT."""
    if x.size == 0 or fs <= 0:
        return np.array([]), np.array([])

    if nperseg is None:
        nperseg = min(len(x), int(2.0 * fs))
        nperseg = max(nperseg, 8)

    try:
        f, pxx = welch(
            x,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
        return f, pxx
    except Exception:
        n = len(x)
        if n == 0:
            return np.array([]), np.array([])
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        pxx = (np.abs(np.fft.rfft(x - np.mean(x))) ** 2) / max(n, 1)
        return f, pxx


def _compute_robust_percentiles(signal: np.ndarray,
                                percentiles: List[float]) -> Dict[float, float]:
    """Calcula percentiles robustos sobre valores finitos."""
    signal_clean = signal[np.isfinite(signal)]
    if signal_clean.size < 5:
        return {p: 0.0 for p in percentiles}
    try:
        vals = np.percentile(signal_clean, percentiles, method="linear")
        return dict(zip(percentiles, vals))
    except Exception:
        mean_val = float(np.mean(signal_clean)) if signal_clean.size > 0 else 0.0
        return {p: mean_val for p in percentiles}


def _compute_rms_amplitude(signal: np.ndarray,
                           center_method: str = "median") -> float:
    """Amplitud RMS tras centrar."""
    signal_clean = signal[np.isfinite(signal)]
    if signal_clean.size == 0:
        return 0.0
    if center_method == "median":
        centered = signal_clean - np.median(signal_clean)
    elif center_method == "mean":
        centered = signal_clean - np.mean(signal_clean)
    else:
        centered = signal_clean
    return float(np.sqrt(np.mean(centered ** 2)))


def _is_valid_lpm(lpm: float) -> bool:
    return 10.0 <= lpm <= 300.0


# ---- salidas vacías ----

def _empty_spec_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "spec_power_4_10": 0.0,
        "band_power_total": 0.0,
        "band_power_fv": 0.0,
        "is_valid_spec": False,
        "flags": flags,
    }


def _empty_amp_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "amp_ptp_mv": 0.0,
        "amp_iqr_mv": 0.0,
        "amp_rms_mv": 0.0,
        "amp_median_mv": 0.0,
        "percentiles_raw": {},
        "is_valid": False,
        "flags": flags,
        "n_samples": 0,
        "window_duration_sec": 0.0,
    }


def _empty_inst_output(flags: List[str], segment_duration_sec: float) -> Dict[str, Any]:
    return {
        "van_index": 0.0,
        "mean_segment_amp_mv": 0.0,
        "std_segment_amp_mv": 0.0,
        "segment_count": 0,
        "segment_duration_sec": segment_duration_sec,
        "is_valid": False,
        "flags": flags,
    }


def _empty_sampen_output(flags: List[str], m: int, r_factor: float) -> Dict[str, Any]:
    return {
        "sampen": 0.0,
        "m": m,
        "r": r_factor,
        "n_points": 0,
        "sigma_input_mv": 0.0,
        "norm_method": "median_zscore",
        "matches_m": 0,
        "matches_m1": 0,
        "is_valid": False,
        "flags": flags,
    }


def _empty_edr_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "rpm": 0.0,
        "edr_confidence": 0.0,
        "resp_energy": 0.0,
        "spectral_purity": 0.0,
        "spectral_snr": 0.0,
        "n_beats_used": 0,
        "is_valid": False,
        "flags": flags,
    }


def _empty_df_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "df_hz": 0.0,
        "df_confidence": 0.0,
        "df_rel_power": 0.0,
        "band_power_total": 0.0,
        "band_power_peak": 0.0,
        "peak_width_hz": 0.0,
        "spectral_flatness": 1.0,
        "is_valid_df": False,
        "flags": flags,
    }
