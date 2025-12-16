# ==============================================================================
# 2. LPM
# ==============================================================================

def _estimate_lpm_rr_from_ecg(w: np.ndarray, fs: float):
    """
    Detector RR robusto V10
    - Basado en envolvente adaptativa
    - Umbral automático
    - Filtro QRS dedicado
    - Fallback por señal cuadrada
    """

    w = _ensure_1d(w)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0, [], []

    # -------------------------------------------------
    # 1. Filtro QRS (5–15 Hz)
    # -------------------------------------------------
    w_filt = _bandpass_filter(w, fs, 5.0, 15.0, order=4)

    # -------------------------------------------------
    # 2. Envolvente
    # -------------------------------------------------
    envelope = np.abs(w_filt)
    envelope_smooth = _lowpass_filter(envelope, fs, fc=8.0, order=4)

    # -------------------------------------------------
    # 3. Umbral adaptativo
    # -------------------------------------------------
    thresh = np.median(envelope_smooth) + 0.6 * np.std(envelope_smooth)

    # Mínimo 200 ms entre latidos (300 LPM máx)
    min_samples = int(0.2 * fs)

    peaks, _ = find_peaks(
        envelope_smooth,
        height=thresh,
        distance=min_samples
    )

    # -------------------------------------------------
    # 4. Fallback si hay pocos picos
    # -------------------------------------------------
    if len(peaks) < 3:
        w_sq = w_filt ** 2
        w_sq_smooth = _lowpass_filter(w_sq, fs, fc=8.0, order=4)

        thresh2 = np.median(w_sq_smooth) + 0.3 * np.std(w_sq_smooth)

        peaks, _ = find_peaks(
            w_sq_smooth,
            height=thresh2,
            distance=min_samples
        )

    # -------------------------------------------------
    # 5. Cálculo de RR
    # -------------------------------------------------
    if len(peaks) < 2:
        return 0.0, [], []

    rr_ms = np.diff(peaks) / fs * 1000.0

    # Filtro fisiológico RR (40–240 LPM)
    valid_mask = (rr_ms > 250.0) & (rr_ms < 1500.0)
    rr_valid = rr_ms[valid_mask]

    if rr_valid.size < 2:
        return 0.0, rr_ms.tolist(), []

    lpm = 60000.0 / float(np.mean(rr_valid))

    if not _is_valid_lpm(lpm):
        return 0.0, rr_ms.tolist(), rr_valid.tolist()

    return float(lpm), rr_ms.tolist(), rr_valid.tolist()

def _estimate_lpm_acf(ecg_window: np.ndarray, fs: float) -> float:
    """
    Estimación de LPM a partir de autocorrelación de la envolvente de energía.

    - En vez de usar la señal cruda, usamos la envolvente (energía QRS).
    - Buscamos el lag dominante en [0.2, 2.0] s.
    """
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0

    # Envolvente de energía (misma que usamos para RR)
    env = _energy_envelope(w, fs, win_ms=120.0)
    if env.size == 0:
        return 0.0

    env_c = env - np.mean(env)
    std = np.std(env_c)
    env_n = env_c / std if std > 0 else env_c

    try:
        acf = correlate(env_n, env_n, mode="full")
        acf = acf[acf.size // 2:]
    except Exception:
        return 0.0

    lags = np.arange(acf.size, dtype=np.float32) / float(fs)
    # Periodos entre 0.2 y 2.0 s (30–300 lpm)
    mask = (lags >= 0.2) & (lags <= 2.0)
    if not np.any(mask):
        return 0.0

    acf_seg = acf[mask]
    if acf_seg.size == 0:
        return 0.0

    # ignoramos el primer punto para evitar el lag≈0
    acf_seg[0] = 0.0
    idx_max = int(np.argmax(acf_seg))
    tau = float(lags[mask][idx_max])
    if tau <= 0.0:
        return 0.0

    lpm = 60.0 / tau
    return float(lpm) if _is_valid_lpm(lpm) else 0.0


def _estimate_lpm_hilbert_fixed(ecg_window: np.ndarray, fs: float) -> float:
    """
    Hilbert CORREGIDO para ECG:
    - Filtra banda QRS (5–15 Hz)
    - Calcula envolvente y la suaviza
    - Aplica Hilbert sobre la envolvente
    - Extrae frecuencia instantánea robusta en banda cardíaca (0.5–3.5 Hz)
    """
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0

    try:
        # 1) Filtro pasa-banda QRS
        w_f = _bandpass_filter(w, fs, 5.0, 15.0, order=4)

        # 2) Envolvente + suavizado
        envelope = np.abs(w_f)
        envelope_smooth = _lowpass_filter(envelope, fs, fc=4.0, order=4)

        # 3) Hilbert sobre la envolvente suavizada
        analytic = hilbert(envelope_smooth)
        phase = np.unwrap(np.angle(analytic))

        # 4) Derivada de fase → frecuencia instantánea
        dphase = np.diff(phase)
        inst_freq_hz = (fs / (2.0 * np.pi)) * dphase

        # 5) Máscara fisiológica (0.5–3.5 Hz = 30–210 LPM)
        mask = (inst_freq_hz > 0.5) & (inst_freq_hz < 3.5)
        inst_freq_valid = inst_freq_hz[mask]
        if inst_freq_valid.size < 10:
            return 0.0

        # 6) Filtro IQR (quita extremos)
        q25 = np.percentile(inst_freq_valid, 25)
        q75 = np.percentile(inst_freq_valid, 75)
        iqr = q75 - q25
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr

        inst_freq_clean = inst_freq_valid[(inst_freq_valid >= lower) & (inst_freq_valid <= upper)]
        if inst_freq_clean.size == 0:
            return 0.0

        # 7) Frecuencia dominante = mediana robusta
        f_median = float(np.median(inst_freq_clean))
        lpm = 60.0 * f_median

    except Exception:
        return 0.0

    return float(lpm) if _is_valid_lpm(lpm) else 0.0

def _estimate_lpm_envelope_spectral(ecg_window: np.ndarray, fs: float) -> float:
    """
    Alternativa: espectro de la envolvente del QRS
    - Más robusto cuando Hilbert se vuelve loco
    """
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0

    # 1. Filtrar banda QRS
    w_f = _bandpass_filter(w, fs, 5.0, 15.0, order=4)

    # 2. Envolvente
    envelope = np.abs(w_f)
    envelope_smooth = _lowpass_filter(envelope, fs, fc=4.0, order=4)

    try:
        from scipy.signal import welch

        f, Pxx = welch(envelope_smooth, fs,
                       nperseg=min(len(envelope_smooth), int(fs * 4)))

        # 3. Banda cardíaca real (0.5–3.5 Hz)
        mask = (f >= 0.5) & (f <= 3.5)
        if not np.any(mask):
            return 0.0

        f_cardiac = f[mask]
        Pxx_cardiac = Pxx[mask]

        peak_idx = int(np.argmax(Pxx_cardiac))
        f_peak = float(f_cardiac[peak_idx])

        # Pico mínimo significativo
        if 0 < peak_idx < len(Pxx_cardiac) - 1:
            peak_power = Pxx_cardiac[peak_idx]
            avg_surround = 0.5 * (Pxx_cardiac[peak_idx - 1] + Pxx_cardiac[peak_idx + 1])
            if peak_power < 1.5 * avg_surround:
                return 0.0

        lpm = 60.0 * f_peak

    except Exception:
        return 0.0

    return float(lpm) if _is_valid_lpm(lpm) else 0.0


def _estimate_lpm_wavelet(ecg_window: np.ndarray, fs: float) -> float:
    """
    Versión simplificada para entornos sin scipy.signal.cwt.
    Devuelve 0.0 para indicar que no hay estimación wavelet.
    """
    return 0.0
    try:
        min_scale = max(1, int(fs / 20.0))
        max_scale = min(100, int(fs / 0.5))
        if min_scale >= max_scale:
            return 0.0
        widths = np.arange(min_scale, max_scale, 2)
        if widths.size == 0:
            return 0.0
        cwt_matrix = cwt(w, morlet2, widths)
        power = np.sum(np.abs(cwt_matrix) ** 2, axis=1)
        if power.size == 0:
            return 0.0
        dom_idx = int(np.argmax(power))
        dom_width = float(widths[dom_idx])
        freq = fs / (2.0 * np.pi * dom_width)
        lpm = 60.0 * freq
        return float(lpm) if _is_valid_lpm(lpm) else 0.0
    except Exception:
        return 0.0


def _should_activate_wavelet(lpm_rr: float, lpm_acf: float,
                             lpm_hilb: float, conf: float,
                             sqi: Optional[float]) -> bool:
    """En este entorno desactivamos el modo wavelet."""
    return False

    if conf < 0.2:
        return True
    if sqi is not None and sqi < 0.2:
        return True
    vals = [v for v in [lpm_rr, lpm_acf, lpm_hilb] if _is_valid_lpm(v)]
    if len(vals) >= 2:
        m = np.mean(vals)
        if m > 0:
            cv = np.std(vals) / m
            if cv > 0.4:
                return True
    return False


def _fuse_lpm_and_confidence(lpm_rr: float, lpm_acf: float,
                             lpm_hilb: float, lpm_wavelet: float = 0.0,
                             rescue_mode: bool = False) -> Tuple[float, float]:
    """
    Fusión robusta de LPM:
      1) Detecta y corrige posibles dobles conteos (RR vs ACF).
      2) Elimina outliers (Hilbert loco, etc.) por coherencia relativa.
      3) Calcula confianza a partir de la dispersión relativa.
    """
    # -------------------------------
    # 0. Definir valores válidos base
    # -------------------------------
    methods_raw = {
        "rr":      float(lpm_rr),
        "acf":     float(lpm_acf),
        "hilbert": float(lpm_hilb),
    }
    if rescue_mode:
        methods_raw["wavelet"] = float(lpm_wavelet)

    # función de validez fisiológica simple
    def _valid(v: float) -> bool:
        return np.isfinite(v) and (20.0 <= v <= 300.0)

    # -------------------------------
    # 1. Doble conteo (RR vs ACF)
    # -------------------------------
    rr_valid = _valid(methods_raw["rr"])
    acf_valid = _valid(methods_raw["acf"])

    if rr_valid and acf_valid:
        rr_v = methods_raw["rr"]
        acf_v = methods_raw["acf"]

        # ratio entre ambos
        big = max(rr_v, acf_v)
        small = min(rr_v, acf_v)
        ratio = big / small if small > 0 else 1.0

        # Heurística de "doble conteo":
        #   - uno claramente mayor (>1.4×)
        #   - el pequeño en rango plausible (40–150)
        if (ratio > 1.4) and (ratio < 2.6) and (40.0 <= small <= 150.0):
            # asumimos que el pequeño es el bueno -> descartamos el grande
            if rr_v > acf_v:
                methods_raw["rr"] = 0.0  # forzamos inválido
            else:
                methods_raw["acf"] = 0.0  # forzamos inválido

    # -------------------------------
    # 2. Selección de "inliers"
    # -------------------------------
    vals_valid = []
    names_valid = []
    for name, v in methods_raw.items():
        if _valid(v):
            names_valid.append(name)
            vals_valid.append(v)

    if not vals_valid:
        return 0.0, 0.0

    vals_arr = np.asarray(vals_valid, dtype=np.float32)

    # si solo hay un método válido, no hay fusión real
    if vals_arr.size == 1:
        lpm_fused = float(vals_arr[0])
        conf = 0.5  # confianza media por solo una fuente
        return lpm_fused, conf

    # mediana como referencia robusta
    med = float(np.median(vals_arr))
    if med <= 0:
        return 0.0, 0.0

    # desviación relativa respecto a la mediana
    rel_dev = np.abs(vals_arr - med) / med

    # inliers = métodos dentro de ±25% de la mediana
    inlier_mask = rel_dev <= 0.25
    if not np.any(inlier_mask):
        # si nadie entra, usamos todos igualmente (caso raro)
        inlier_mask = np.ones_like(rel_dev, dtype=bool)

    vals_in = vals_arr[inlier_mask]
    names_in = [n for n, m in zip(names_valid, inlier_mask) if m]

    # -------------------------------
    # 3. Pesos según método (solo inliers)
    # -------------------------------
    base_weights = {
        "rr": 0.50,
        "acf": 0.35,
        "hilbert": 0.15,
        "wavelet": 0.40,
    }

    ws = []
    for n in names_in:
        ws.append(base_weights.get(n, 0.20))

    ws_arr = np.asarray(ws, dtype=np.float32)
    if np.sum(ws_arr) > 0:
        ws_arr /= np.sum(ws_arr)
    else:
        ws_arr = np.ones_like(ws_arr) / len(ws_arr)

    lpm_fused = float(np.sum(vals_in * ws_arr))

    # -------------------------------
    # 4. Confianza basada en dispersión
    # -------------------------------
    if lpm_fused > 0:
        diff_rel = np.abs(vals_in - lpm_fused) / lpm_fused
        cv = float(np.sum(diff_rel * ws_arr))
        conf = 1.0 / (1.0 + 2.0 * cv)
    else:
        conf = 0.0

    # más métodos coherentes → un poco más de confianza
    m_factor = min(len(vals_in), 3) / 3.0  # 1 método -> 0.33, 3+ -> 1.0
    conf *= m_factor

    conf = float(np.clip(conf, 0.0, 1.0))
    return lpm_fused, conf

def compute_lpm_v10(ecg_window: np.ndarray, fs: float,
                    sqi: Optional[float] = None) -> Dict[str, Any]:
    flags: List[str] = []

    # -------------------------------------------------------------------------
    # Constantes de ajuste fino
    # -------------------------------------------------------------------------
    HILBERT_LOW_HR_THRESH = 70.0           # <70 LPM → Hilbert fuera de la fusión
    ACF_INCOHERENCE_DIFF_REL = 0.45        # >45% de diferencia RR vs ACF → ACF outlier

    # -------------------------------------------------------------------------
    # Validación básica de fs y ventana
    # -------------------------------------------------------------------------
    if not _validate_fs(fs):
        flags.append("LPM_INVALID_FS")
        return {
            "lpm": 0.0,
            "lpm_rr": 0.0,
            "lpm_acf": 0.0,
            "lpm_hilbert": 0.0,
            "lpm_wavelet": 0.0,
            "rr_ms_all": [],
            "rr_ms_valid": [],
            "n_beats": 0,
            "rr_cv": 0.0,
            "confidence": 0.0,
            "rescue_mode": False,
            "is_valid": False,
            "flags": flags,
        }

    w = _ensure_1d(ecg_window)
    if w.size < int(2 * fs):
        flags.append("LPM_SHORT_WINDOW")
        return {
            "lpm": 0.0,
            "lpm_rr": 0.0,
            "lpm_acf": 0.0,
            "lpm_hilbert": 0.0,
            "lpm_wavelet": 0.0,
            "rr_ms_all": [],
            "rr_ms_valid": [],
            "n_beats": 0,
            "rr_cv": 0.0,
            "confidence": 0.0,
            "rescue_mode": False,
            "is_valid": False,
            "flags": flags,
        }

    # -------------------------------------------------------------------------
    # Estimadores individuales
    # -------------------------------------------------------------------------
    lpm_rr, rr_ms_all, rr_ms_valid = _estimate_lpm_rr_from_ecg(w, fs)
    lpm_acf = _estimate_lpm_acf(w, fs)

    # Hilbert "nuevo": primero envolvente+Hilbert, luego fallback espectral si se dispara
    lpm_hilb_raw = _estimate_lpm_hilbert_fixed(w, fs)
    if (not _is_valid_lpm(lpm_hilb_raw)) or (lpm_hilb_raw < 30.0) or (lpm_hilb_raw > 200.0):
        lpm_hilb_raw = _estimate_lpm_envelope_spectral(w, fs)

    # Si aun así es absurdo, lo dejamos solo para logging
    if (not _is_valid_lpm(lpm_hilb_raw)) or (lpm_hilb_raw < 20.0) or (lpm_hilb_raw > 220.0):
        lpm_hilb_raw = 0.0

    lpm_hilb = float(lpm_hilb_raw)

    # -------------------------------------------------------------------------
    # Test de dobles conteos: LPM_RR ≈ 2 × LPM_ACF
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_rr) and _is_valid_lpm(lpm_acf) and lpm_rr > 130.0:
        ratio = lpm_rr / lpm_acf if lpm_acf > 0 else np.inf
        if 1.7 < ratio < 2.3 and 60.0 <= lpm_acf <= 120.0:
            flags.append("LPM_DOUBLE_COUNT_CORRECTED")
            lpm_rr = 0.0

    # -------------------------------------------------------------------------
    # NUEVO: invalidar ACF cuando es incoherente con RR (ACF << RR)
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_rr) and _is_valid_lpm(lpm_acf):
        diff_rel_rr_acf = abs(lpm_rr - lpm_acf) / max(min(lpm_rr, lpm_acf), 1e-6)
        # Nos preocupan sobre todo los casos ACF muy por debajo de RR
        if (diff_rel_rr_acf > ACF_INCOHERENCE_DIFF_REL) and (lpm_acf < lpm_rr):
            flags.append("LPM_ACF_OUTLIER_VS_RR")
            lpm_acf = 0.0

    # -------------------------------------------------------------------------
    # Fusión CORE (RR + ACF) SIN Hilbert
    # -------------------------------------------------------------------------
    lpm_wave = 0.0
    rescue_mode = False

    lpm_core, conf_core = _fuse_lpm_and_confidence(
        lpm_rr, lpm_acf, 0.0, lpm_wavelet=0.0, rescue_mode=False
    )

    lpm_hilb_for_fusion = 0.0

    # -------------------------------------------------------------------------
    # NUEVO: Hilbert fuera de fusión en ritmos bajos (LPM_core < 70)
    #  - Se sigue calculando y logueando, pero no entra en la mezcla
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_core) and (lpm_core < HILBERT_LOW_HR_THRESH):
        # Solo informativo, para traza
        flags.append("LPM_HILB_DISABLED_LOW_HR")
        # lpm_hilb_for_fusion se queda en 0.0
    else:
        # Coherencia Hilbert vs núcleo (RR+ACF)
        #  - Solo entra en la fusión si está cerca del core
        if _is_valid_lpm(lpm_core) and _is_valid_lpm(lpm_hilb):
            diff_rel_hilb_core = abs(lpm_hilb - lpm_core) / max(lpm_core, 1e-6)
            if diff_rel_hilb_core <= 0.25:   # ≤ 25% de diferencia → confiable
                lpm_hilb_for_fusion = lpm_hilb
            else:
                flags.append("LPM_HILB_OUTLIER")

    # -------------------------------------------------------------------------
    # Fusión FINAL (RR + ACF [+ Hilbert si es coherente y HR no es bajo])
    # -------------------------------------------------------------------------
    lpm_fused, conf_final = _fuse_lpm_and_confidence(
        lpm_rr, lpm_acf, lpm_hilb_for_fusion, lpm_wavelet=0.0, rescue_mode=rescue_mode
    )

    # -------------------------------------------------------------------------
    # Métrica de variabilidad RR (% CV)
    # -------------------------------------------------------------------------
    n_beats = len(rr_ms_valid) + 1 if len(rr_ms_valid) > 0 else 0
    rr_cv = 0.0
    if len(rr_ms_valid) >= 3:
        mean_rr = np.mean(rr_ms_valid)
        if mean_rr > 0:
            rr_cv = float(np.std(rr_ms_valid) / mean_rr * 100.0)
            rr_cv = min(rr_cv, 50.0)   # saturación anti-explosión en 108

    # -------------------------------------------------------------------------
    # Coherencia entre estimadores CORE (RR y ACF) vs LPM_fused
    #   - Hilbert FUERA de este test
    # -------------------------------------------------------------------------
    core_candidates: List[float] = []
    for v in [lpm_rr, lpm_acf]:
        if _is_valid_lpm(v):
            core_candidates.append(float(v))

    if _is_valid_lpm(lpm_fused) and len(core_candidates) >= 2:
        vals_arr = np.asarray(core_candidates, dtype=np.float32)
        diff_rel = np.abs(vals_arr - lpm_fused) / max(lpm_fused, 1e-6)
        max_diff_core = float(np.max(diff_rel))
        if max_diff_core > 0.35:
            flags.append("LPM_INCONSISTENT")

    # -------------------------------------------------------------------------
    # Hilbert como outlier (SOLO INFORMATIVO)
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_fused) and _is_valid_lpm(lpm_hilb):
        diff_rel_hilb = abs(lpm_hilb - lpm_fused) / max(lpm_fused, 1e-6)
        if diff_rel_hilb > 0.7:
            flags.append("LPM_HILB_OUTLIER")

    # -------------------------------------------------------------------------
    # Gate por SQI desactivado en este modo (debug)
    # -------------------------------------------------------------------------
    # if sqi is not None and sqi < 0.2:
    #     flags.append("LPM_LOW_SQI")

    # -------------------------------------------------------------------------
    # Decisión final de validez (modo debug: sin gate)
    # -------------------------------------------------------------------------
    is_valid = True

    return {
        "lpm": float(lpm_fused),
        "lpm_rr": float(lpm_rr),
        "lpm_acf": float(lpm_acf),
        "lpm_hilbert": float(lpm_hilb),
        "lpm_wavelet": float(lpm_wave),
        "rr_ms_all": rr_ms_all,
        "rr_ms_valid": rr_ms_valid,
        "n_beats": int(n_beats),
        "rr_cv": float(rr_cv),
        "confidence": float(conf_final),
        "rescue_mode": bool(rescue_mode),
        "is_valid": bool(is_valid),
        "flags": flags,
    }

def _lowpass_filter(signal: np.ndarray, fs: float, fc: float = 8.0, order: int = 4) -> np.ndarray:
    """
    Filtro pasa-bajo Butterworth estable para envolventes y suavizados.
    """
    if fs <= 0 or fc <= 0:
        return signal

    nyq = 0.5 * fs
    if fc >= nyq:
        return signal

    normal_cutoff = fc / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, signal)

def smooth_lpm_temporal(lpm_series: Sequence[float],
                        conf_series: Sequence[float],
                        min_conf: float = 0.6,
                        alpha: float = 0.3) -> List[float]:
    """
    Suavizado temporal simple (EMA) de la serie de LPM:
    - Solo suaviza cuando la confianza >= min_conf
    - No modifica puntos de baja confianza (para no maquillar problemas)
    - alpha controla cuánto sigue al valor nuevo (0.3 = bastante suave)
    """
    smoothed: List[float] = []
    prev_smoothed: Optional[float] = None

    for lpm, conf in zip(lpm_series, conf_series):
        # Si el valor no es válido o la confianza es baja, no suavizamos
        if (not _is_valid_lpm(lpm)) or (conf < min_conf):
            smoothed.append(float(lpm))
            # No actualizamos prev_smoothed para no arrastrar valores dudosos
            continue

        if prev_smoothed is None:
            current = float(lpm)
        else:
            current = float(alpha * lpm + (1.0 - alpha) * prev_smoothed)

        smoothed.append(current)
        prev_smoothed = current

    return smoothed
