# ==============================================================================
# 3. DF_HZ
# ==============================================================================

# Banda fisiológica de frecuencia dominante (Hz)
PHYSIOLOGICAL_BAND = (0.7, 3.0)   # ~42–180 lpm

# Umbrales de confianza y potencia relativa
STRONG_CONFIDENCE  = 0.35
MEDIUM_CONFIDENCE  = 0.24
STRONG_REL_POWER   = 0.25
MEDIUM_REL_POWER   = 0.15

def get_df_weight(df_tag: str,
                  df_confidence: float,
                  df_rel_power: float,
                  df_strength: str = None) -> float:
    """
    Devuelve un peso 0..1 que indica cuánto debe influir DF_HZ
    en la decisión final de shock / no shock.
    """

    # Peso base por etiqueta
    if df_tag == "physiological_clean":
        base = 0.7
    elif df_tag == "physiological_acceptable":
        base = 0.4
    elif df_tag == "physiological_weak":
        base = 0.2
    elif df_tag == "clean_single_peak":
        # Se tratará aparte en la fusión (modo pro-shock),
        # pero dejamos un peso base alto.
        base = 0.8
    else:
        base = 0.0

    # Ajuste según fuerza global (opcional)
    if df_strength == "strong":
        base *= 1.0
    elif df_strength == "medium":
        base *= 0.8
    elif df_strength == "weak":
        base *= 0.6

    # Ajuste por confianza
    if df_confidence < MEDIUM_CONFIDENCE:
        base *= 0.5
    elif df_confidence < STRONG_CONFIDENCE:
        base *= 0.8

    # Ajuste por potencia relativa
    if df_rel_power < MEDIUM_REL_POWER:
        base *= 0.5
    elif df_rel_power < STRONG_REL_POWER:
        base *= 0.8

    # Clamp final
    base = max(0.0, min(base, 0.9))
    return base


def compute_df_hz_v10(ecg_window: np.ndarray, fs: float,
                      band_low: float = 0.5,
                      band_high: float = 12.0) -> Dict[str, Any]:
    flags: List[str] = []

    # ----------------------------
    # 0. Validaciones básicas
    # ----------------------------
    if not _validate_fs(fs):
        flags.append("DF_INVALID_FS")
        return _empty_df_output(flags)

    w = _ensure_1d(ecg_window)
    min_samples = int(1.5 * fs)
    if w.size < min_samples:
        flags.append("DF_SHORT_WINDOW")
        return _empty_df_output(flags)

    # ----------------------------
    # 1. Filtro + PSD
    # ----------------------------
    w_filt = _bandpass_filter(w, fs, band_low, band_high, order=4)
    if w_filt.size == 0:
        flags.append("DF_FILTER_FAILED")
        return _empty_df_output(flags)

    f, pxx = _compute_psd_welch(w_filt, fs)
    if f.size == 0 or pxx.size == 0:
        flags.append("DF_PSD_FAILED")
        return _empty_df_output(flags)

    band_mask = (f >= band_low) & (f <= band_high)
    if not np.any(band_mask):
        flags.append("DF_NO_BAND_POWER")
        return _empty_df_output(flags)

    f_band = f[band_mask]
    pxx_band = pxx[band_mask]

    # ----------------------------
    # 2. Búsqueda de picos
    # ----------------------------
    try:
        max_pxx = float(np.max(pxx_band))
        height = max_pxx * 0.1 if max_pxx > 0 else 0.0
        distance = max(1, len(pxx_band) // 20)

        peaks, properties = find_peaks(
            pxx_band,
            height=height,
            distance=distance,
            prominence=height * 0.5,
        )
    except Exception:
        peaks = np.array([], dtype=int)
        properties = {"peak_heights": np.array([])}

    n_peaks_found = int(peaks.size)

    # Flag de multi-picos (sobre TODOS los picos, no solo fisiológicos)
    if n_peaks_found > 1:
        flags.append("DF_MULTIPLE_PEAKS")

    # ----------------------------
    # 3. PRIORIZACIÓN FISIOLÓGICA
    #    (0.7–3.0 Hz ≈ 42–180 lpm)
    # ----------------------------
    physio_low = 0.7
    physio_high = 3.0

    dominant_peak_idx: int
    peak_power: float

    if n_peaks_found > 0:
        peak_heights = properties.get("peak_heights", np.array([]))

        # 3.1 Filtrar picos en banda fisiológica
        physiological_peaks = []
        for i, peak_idx in enumerate(peaks):
            peak_freq = float(f_band[peak_idx])
            if physio_low <= peak_freq <= physio_high:
                peak_height = float(peak_heights[i])
                physiological_peaks.append((int(peak_idx), peak_height))

        if physiological_peaks:
            # Tenemos picos fisiológicos -> elegimos el más alto
            physiological_peaks.sort(key=lambda x: x[1], reverse=True)
            dominant_peak_idx = physiological_peaks[0][0]
            peak_power = physiological_peaks[0][1]
            flags.append("DF_PHYSIOLOGICAL_PEAK_SELECTED")
        else:
            # No hay picos fisiológicos -> usar dominante original (no fisiológico)
            idx_highest = int(np.argmax(peak_heights))
            dominant_peak_idx = int(peaks[idx_highest])
            peak_power = float(peak_heights[idx_highest])
            flags.append("DF_NON_PHYSIOLOGICAL_DOMINANT")
    else:
        # No se han detectado picos con find_peaks -> fallback al máximo global
        idx_max = int(np.argmax(pxx_band))
        dominant_peak_idx = idx_max
        peak_power = float(pxx_band[idx_max])

        peak_freq = float(f_band[dominant_peak_idx])
        if not (physio_low <= peak_freq <= physio_high):
            flags.append("DF_NO_PHYSIOLOGICAL_PEAKS")
        else:
            flags.append("DF_PHYSIOLOGICAL_PEAK_SELECTED")

    # ----------------------------
    # 4. DF_HZ y potencias
    # ----------------------------
    df_hz = float(f_band[dominant_peak_idx])
    if not (band_low <= df_hz <= band_high):
        flags.append("DF_OUT_OF_RANGE")
        df_hz = float(np.clip(df_hz, band_low, band_high))

    band_power_total = float(np.trapz(pxx_band, f_band))

    peak_mask = (f_band >= df_hz - 0.5) & (f_band <= df_hz + 0.5)
    if np.any(peak_mask):
        band_power_peak = float(np.trapz(pxx_band[peak_mask], f_band[peak_mask]))
    else:
        band_power_peak = 0.0

    if band_power_total > 0:
        df_rel_power = band_power_peak / band_power_total
    else:
        df_rel_power = 0.0
        flags.append("DF_LOW_POWER")

    # ----------------------------
    # 5. Spectral flatness
    # ----------------------------
    try:
        if _spectral_flatness is not None:
            spectral_flatness_val = float(_spectral_flatness(pxx_band)[0])
        else:
            pxx_pos = pxx_band[pxx_band > 0]
            if pxx_pos.size >= 2:
                geo_mean = float(np.exp(np.mean(np.log(pxx_pos))))
                arith_mean = float(np.mean(pxx_pos))
                spectral_flatness_val = geo_mean / (arith_mean + 1e-12)
            else:
                spectral_flatness_val = 1.0
    except Exception:
        spectral_flatness_val = 1.0

    spectral_flatness_val = float(np.clip(spectral_flatness_val, 0.0, 1.0))

    # ----------------------------
    # 6. Confianza
    # ----------------------------
    confidence = 1.0

    # Potencia relativa del pico
    if df_rel_power < 0.3:
        confidence *= 0.5
    elif df_rel_power < 0.5:
        confidence *= 0.7

    # Flatness (cuanto más plana, peor)
    if spectral_flatness_val > 0.8:
        confidence *= 0.4
    elif spectral_flatness_val > 0.6:
        confidence *= 0.7

    # Ancho del pico
    try:
        widths, _, _, _ = peak_widths(
            pxx_band,
            [dominant_peak_idx],
            rel_height=0.5,
        )
        peak_width_hz = float(widths[0] * (f_band[1] - f_band[0]))
    except Exception:
        peak_width_hz = 0.0

    if peak_width_hz > 2.0:
        confidence *= 0.5
    elif peak_width_hz > 1.0:
        confidence *= 0.8

    # Penalización ligera si hay muchos picos (espectro complejo)
    if n_peaks_found > 2:
        confidence *= 0.7

    confidence = float(np.clip(confidence, 0.0, 1.0))

    # ----------------------------
    # 8. NUEVA CLASIFICACIÓN DF (simple, clara, calibrada)
    # ----------------------------
    is_valid_df, df_tag = classify_df_window(
        df_hz=df_hz,
        conf=confidence,
        rel_power=df_rel_power,
        flatness=spectral_flatness_val,
    )

    is_physio = (physio_low <= df_hz <= physio_high)
    has_physio_peak = ("DF_PHYSIOLOGICAL_PEAK_SELECTED" in flags)

    if is_valid_df:
        # CASO 1: Pico fisiológico priorizado
        if is_physio and has_physio_peak:
            # Relajamos los umbrales para etiquetar clean/acceptable/weak
            if confidence >= 0.30 and df_rel_power >= 0.20:
                df_strength = "strong"
                df_tag = "physiological_clean"
            elif confidence >= 0.20 and df_rel_power >= 0.10:
                df_strength = "medium"
                df_tag = "physiological_acceptable"
            else:
                # Sigue siendo válido, pero lo marcamos como weak
                df_strength = "weak"
                df_tag = "physiological_weak"

        # CASO 2: Frecuencia en rango fisiológico pero sin flag de priorización
        elif is_physio and not has_physio_peak:
            # DF en banda fisiológica pero duda sobre el pico -> weak
            df_strength = "weak"
            df_tag = "physiological_weak"

        # CASO 3: Algún incoherente (flag fisiológico pero df_hz fuera de rango)
        elif (not is_physio) and has_physio_peak:
            df_strength = "none"
            df_tag = "error_physio_not_in_range"

        # CASO 4: No fisiológico -> usar clasificación espectral
        else:
            has_multi = ("DF_MULTIPLE_PEAKS" in flags)

            # Clasificación de fuerza (umbrales algo relajados)
            if confidence >= 0.30 and df_rel_power >= 0.15 and peak_width_hz <= 1.5:
                df_strength = "strong"
            elif confidence >= 0.20 and df_rel_power >= 0.10:
                df_strength = "medium"
            else:
                df_strength = "weak"

            # Clasificación de tipo espectral
            if df_strength == "strong" and not has_multi:
                df_tag = "clean_single_peak"
            elif df_strength in ("strong", "medium") and has_multi:
                df_tag = "structured_multi_peak"
            else:
                df_tag = "noisy_or_uncertain"
    else:
        df_tag = "invalid"
        df_strength = "none"

    # ----------------------------
    # 9. Salida
    # ----------------------------
    return {
        "df_hz": float(df_hz),
        "df_confidence": float(confidence),
        "df_rel_power": float(df_rel_power),
        "spectral_flatness": float(spectral_flatness_val),
        "is_valid_df": bool(is_valid_df),
        "df_tag": df_tag,
        "flags": flags,
    }
