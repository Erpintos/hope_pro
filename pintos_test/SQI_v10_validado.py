# ==============================================================================
# 1. SQI v2 – Espectral + Morfológico (SFM + s_QRS + Kurtosis)
# ==============================================================================

def _empty_sqi(flags):
    return {
        "sqi": 0.0,
        "sqi_struct": 0.0,
        "sqi_struct_raw": 0.0,
        "sqi_spec": 0.0,
        "sqi_morph": 0.0,
        "k_sqi": 0.0,
        "p_ecg_ratio_4_30": 0.0,
        "p_ecg_ratio_5_15": 0.0,
        "spectral_flatness": 1.0,
        "hf_ratio": 0.0,
        "lf_ratio": 0.0,
        "clipping_pct": 0.0,
        "kurtosis": 3.0,
        "n_qrs": 0,
        "is_valid": False,
        "flags": flags,
    }


def compute_sqi_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    SQI v2 – Espectral + Morfológico (ECG 4–30 Hz + Kurtosis)
    NO incluye aún penalización por ruido (NoiseIndex).
    Esa penalización se aplica en compute_metrics_v10.
    """

    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("SQI_INVALID_FS")
        return _empty_sqi(flags)

    w = _ensure_1d(ecg_window)
    if w.size < int(fs):
        flags.append("SQI_SHORT_WINDOW")
        return _empty_sqi(flags)

    # -----------------------------
    # 1) CENTRADO Y AMPLITUD
    # -----------------------------
    w_centered = w - np.median(w)
    std = float(np.std(w_centered))

    AMP_MIN = 0.02
    AMP_MAX = 3.0

    if std < AMP_MIN or std > AMP_MAX:
        flags.append("SQI_BAD_AMPLITUDE")

    # -----------------------------
    # 2) CLIPPING
    # -----------------------------
    max_abs = float(np.max(np.abs(w_centered)) + 1e-9)
    clipped = int(np.sum(np.abs(w_centered) > 0.95 * max_abs))
    clipping_pct = clipped / float(w_centered.size)

    if clipping_pct > 0.10:
        flags.append("SQI_HEAVY_CLIPPING")

    # -----------------------------
    # 3) ESPECTRO (WELCH) PARA SQI_ESPECTRAL
    # -----------------------------
    from scipy.signal import welch

    f, Pxx = welch(
        w_centered,
        fs=fs,
        nperseg=min(len(w_centered), int(2 * fs)),
        noverlap=int(fs),
        scaling="density",
    )

    Pxx = np.asarray(Pxx, dtype=np.float64)
    total_power = float(np.sum(Pxx) + 1e-12)

    band_ecg_5_15 = (f >= 5.0) & (f <= 15.0)
    band_hf = (f >= 40.0) & (f <= min(100.0, fs / 2.0 - 1.0))
    band_lf = (f >= 0.0) & (f < 0.5)

    p_ecg = float(np.sum(Pxx[band_ecg_5_15]))
    p_hf = float(np.sum(Pxx[band_hf]))
    p_lf = float(np.sum(Pxx[band_lf]))

    p_ecg_ratio_5_15 = p_ecg / total_power
    hf_ratio = p_hf / total_power
    lf_ratio = p_lf / total_power

    # -----------------------------
    # 4) SPECTRAL FLATNESS (SFM)
    # -----------------------------
    P_safe = Pxx + 1e-20
    spectral_flatness = float(
        np.exp(np.mean(np.log(P_safe))) / np.mean(P_safe)
    )

    # -----------------------------
    # 5) SQI ESPECTRAL
    # -----------------------------
    sqi_spec = p_ecg_ratio_5_15 * (1.0 - hf_ratio)
    sqi_spec = float(np.clip(sqi_spec / 0.5, 0.0, 1.0))

    # Penalización por ruido blanco
    if spectral_flatness > 0.7:
        sqi_spec *= 0.3
        flags.append("SQI_WHITE_NOISE_STRONG")
    elif spectral_flatness > 0.6:
        sqi_spec *= 0.6
        flags.append("SQI_WHITE_NOISE_MODERATE")

    # Penalización por ruido HF más suave
    if hf_ratio > 0.25:
        sqi_spec *= 0.4
        flags.append("SQI_HF_NOISE_STRONG")
    elif hf_ratio > 0.15:
        sqi_spec *= 0.7
        flags.append("SQI_HF_NOISE_MODERATE")

    # Deriva LF
    if lf_ratio > 0.20:
        sqi_spec *= 0.6
        flags.append("SQI_LF_DRIFT")

    sqi_spec = float(np.clip(sqi_spec, 0.0, 1.0))

    # -----------------------------
    # 6) BLOQUE MORFOLÓGICO ESPECTRAL + KURTOSIS
    # -----------------------------
    sqi_morph, k_sqi, K, n_qrs, p_ecg_ratio_4_30 = _compute_morphological_sqi_v2(
        w_centered, fs
    )

    # SQI_struct bruto (SIN ruido): estructura cardiaca pura
    sqi_struct_raw = float(
        np.sqrt((sqi_morph ** 2) * max(k_sqi, 1e-6))
    )
    sqi_struct_raw = float(np.clip(sqi_struct_raw, 0.0, 1.0))

    # De momento, SQI_struct = SQI_struct_raw (la penalización por ruido
    # se aplica luego en compute_metrics_v10)
    sqi_struct = sqi_struct_raw

    # -----------------------------
    # 7) SQI PERIÓDICO SIMPLE
    # -----------------------------
    # Sin detección de QRS aquí: dejamos un valor neutro alto
    sqi_per = 0.8

    # -----------------------------
    # 8) FUSIÓN GEOMÉTRICA PARA SQI_total
    # -----------------------------
    # Pesos: estructura (morph+K) manda, luego espectro, luego periodicidad
    alpha, beta, gamma = 0.6, 0.3, 0.1
    s = alpha + beta + gamma
    alpha /= s
    beta /= s
    gamma /= s

    comps = np.array([
        max(sqi_struct_raw, 1e-6),
        max(sqi_spec, 1e-6),
        max(sqi_per, 1e-6),
    ])

    exps = np.array([alpha, beta, gamma])
    sqi_total = float(np.exp(np.sum(exps * np.log(comps))))
    sqi_total = float(np.clip(sqi_total, 0.0, 1.0))

    # -----------------------------
    # 9) VETOS DUROS (SIN RUIDO AÚN)
    # -----------------------------
    is_valid = True

    if std < AMP_MIN or std > AMP_MAX:
        is_valid = False
        flags.append("SQI_AMPLITUDE_VETO")

    if clipping_pct > 0.15:
        is_valid = False
        flags.append("SQI_CLIPPING_VETO")

    # Ruido blanco extremo con poca estructura
    if spectral_flatness > 0.75 and sqi_struct_raw < 0.2:
        is_valid = False
        flags.append("SQI_WHITE_NOISE_VETO")

    return {
        "sqi": float(sqi_total),          # SQI_total (sin ruido explícito)
        "sqi_struct": float(sqi_struct),  # se sobrescribe luego con penalización
        "sqi_struct_raw": float(sqi_struct_raw),
        "sqi_spec": float(sqi_spec),
        "sqi_morph": float(sqi_morph),
        "k_sqi": float(k_sqi),
        "p_ecg_ratio_4_30": float(p_ecg_ratio_4_30),
        "p_ecg_ratio_5_15": float(p_ecg_ratio_5_15),
        "spectral_flatness": float(spectral_flatness),
        "hf_ratio": float(hf_ratio),
        "lf_ratio": float(lf_ratio),
        "clipping_pct": float(clipping_pct),
        "kurtosis": float(K),
        "n_qrs": int(n_qrs),
        "is_valid": bool(is_valid),
        "flags": flags,
    }

def _compute_morphological_sqi_v2(
    w_centered: np.ndarray,
    fs: float,
) -> Tuple[float, float, float, int, float]:
    """
    Bloque morfológico-espectral simplificado (sin detección de QRS):
      - sqi_morph: cuánto de la energía está en banda ECG (4-30 Hz)
      - k_sqi: qué tan impulsiva es la señal (kurtosis)
      - K: kurtosis bruta
      - n_qrs: 0 (no contamos picos aquí)
      - p_ecg_ratio: ratio de energía en 4-30 Hz

    Esto nos da una 'estructura cardiaca pura' estable:
      sqi_struct_raw = sqrt(sqi_morph^2 * k_sqi)
    """

    n = w_centered.size
    if n < int(0.5 * fs):
        # Ventana demasiado corta
        return 0.0, 0.0, 3.0, 0, 0.0

    # -----------------------------
    # 1) KURTOSIS TEMPORAL
    # -----------------------------
    std = float(np.std(w_centered))
    if std > 0.0:
        z = (w_centered - float(np.mean(w_centered))) / std
        K = float(np.mean(z ** 4))
    else:
        K = 3.0

    # Mapeo de K → k_sqi más EXIGENTE
    #   K <= 3   → 0.0 (ruido gaussiano)
    #   K >= 9   → 1.0 (muy impulsivo, QRS fuertes)
    if K <= 3.0:
        k_sqi = 0.0
    elif K >= 11.0:
        k_sqi = 1.0
    else:
        k_sqi = (K - 3.0) / (11.0 - 3.0)

    k_sqi = float(np.clip(k_sqi, 0.0, 1.0))

    # -----------------------------
    # 2) ENERGÍA EN BANDA ECG (4–30 Hz)
    # -----------------------------
    from scipy.signal import welch

    try:
        f, Pxx = welch(
            w_centered,
            fs=fs,
            nperseg=min(n, int(2 * fs)),
            noverlap=int(fs),
            scaling="density",
        )
    except Exception:
        return 0.0, 0.0, K, 0, 0.0

    Pxx = np.asarray(Pxx, dtype=np.float64)
    if Pxx.size == 0:
        return 0.0, 0.0, K, 0, 0.0

    total_power = float(np.sum(Pxx) + 1e-12)
    band_ecg = (f >= 4.0) & (f <= 30.0)
    p_ecg = float(np.sum(Pxx[band_ecg]))
    p_ecg_ratio = p_ecg / total_power

    # Mapeo p_ecg_ratio → sqi_morph más EXIGENTE:
    #   <= 0.10 → 0.0 (poca energía cardiaca)
    #   >= 0.50 → 1.0 (mucha energía en 4–30 Hz)
    if p_ecg_ratio <= 0.10:
        sqi_morph = 0.0
    elif p_ecg_ratio >= 0.50:
        sqi_morph = 1.0
    else:
        sqi_morph = (p_ecg_ratio - 0.10) / (0.50 - 0.10)

    sqi_morph = float(np.clip(sqi_morph, 0.0, 1.0))

    # No contamos QRS aquí: lo dejamos a 0
    n_qrs = 0

    # Añade debug en _compute_morphological_sqi_v2:
    print(f"DEBUG: p_ecg_ratio={p_ecg_ratio:.3f}, K={K:.2f}, "
      f"sqi_morph={sqi_morph:.3f}, k_sqi={k_sqi:.3f}")

    return sqi_morph, k_sqi, K, n_qrs, p_ecg_ratio

# ----------------------------------------------------------------------
# NOISE INDEX V10 – ÍNDICE DE RUIDO GLOBAL (0–1)
# ----------------------------------------------------------------------

def compute_noise_index_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    Índice de ruido global (0–1), independiente del SQI.

    Usa:
      - HF_ratio: energía 40–100 Hz / total      → ruido muscular
      - LF_ratio: energía 0–0.5 Hz / total      → deriva / movimiento lento
      - spectral_flatness (SFM)                 → ruido blanco / espectro plano
      - van_index: variación de amplitud entre segmentos (movimiento/RCP)

    NoiseIndex ≈ combinación ponderada + compresión no lineal:
        raw = 0.35 * HF_norm +
              0.35 * SFM_norm +
              0.20 * VAN_norm +
              0.10 * LF_norm

        noise_index = sqrt(raw)   # estira valores bajos
    """

    flags: List[str] = []

    # Validación básica
    if not _validate_fs(fs):
        flags.append("NOISE_INVALID_FS")
        return _empty_noise_output(flags)

    w = _ensure_1d(ecg_window)
    n = w.size

    if n == 0:
        flags.append("NOISE_EMPTY_SIGNAL")
        return _empty_noise_output(flags)

    if n < int(1.0 * fs):  # al menos 1 s de ventana
        flags.append("NOISE_SHORT_WINDOW")
        return _empty_noise_output(flags)

    # -----------------------------
    # 1) CENTRADO
    # -----------------------------
    w_centered = w - np.median(w)

    # -----------------------------
    # 2) ESPECTRO (WELCH)
    # -----------------------------
    try:
        f, Pxx = welch(
            w_centered,
            fs=fs,
            nperseg=min(n, int(2 * fs)),
            noverlap=int(fs),
            scaling="density",
        )
    except Exception:
        flags.append("NOISE_WELCH_ERROR")
        return _empty_noise_output(flags)

    Pxx = np.asarray(Pxx, dtype=np.float64)
    if Pxx.size == 0 or f.size == 0:
        flags.append("NOISE_EMPTY_SPECTRUM")
        return _empty_noise_output(flags)

    total_power = float(np.sum(Pxx) + 1e-12)

    # Bandas
    band_hf = (f >= 40.0) & (f <= min(100.0, fs / 2.0 - 1.0))
    band_lf = (f >= 0.0) & (f < 0.5)

    p_hf = float(np.sum(Pxx[band_hf]))
    p_lf = float(np.sum(Pxx[band_lf]))

    hf_ratio = p_hf / total_power
    lf_ratio = p_lf / total_power

    # -----------------------------
    # 3) SPECTRAL FLATNESS (SFM)
    # -----------------------------
    P_safe = Pxx + 1e-20
    arithmetic_mean = float(np.mean(P_safe))
    geometric_mean = float(np.exp(np.mean(np.log(P_safe))))
    spectral_flatness = float(geometric_mean / (arithmetic_mean + 1e-20))
    # 0 → muy estructurado, 1 → muy plano (ruido blanco)

    # -----------------------------
    # 4) VAN INDEX (variación amplitud entre segmentos)
    # -----------------------------
    seg_len = int(0.5 * fs)  # segmentos de 0.5 s
    if seg_len > 0 and n >= seg_len * 3:
        n_segs = n // seg_len
        seg_rms = []
        for i in range(n_segs):
            seg = w_centered[i * seg_len:(i + 1) * seg_len]
            if seg.size > 0:
                rms = float(np.sqrt(np.mean(seg ** 2)))
                seg_rms.append(rms)
        seg_rms = np.asarray(seg_rms, dtype=np.float64)
        if seg_rms.size >= 2:
            mean_rms = float(np.mean(seg_rms) + 1e-12)
            std_rms = float(np.std(seg_rms))
            van_index = float(np.clip(std_rms / mean_rms, 0.0, 3.0)) / 3.0
        else:
            van_index = 0.0
    else:
        van_index = 0.0

    # -----------------------------
    # 5) NORMALIZACIONES (0–1) – MUCHO MÁS AGRESIVAS
    # -----------------------------
    # HF: que a partir de ~0.05 ya empiece a dispararse
    hf_norm = float(np.clip(hf_ratio / 0.15, 0.0, 1.0))

    # LF: deriva importante ya a partir de ~0.10
    lf_norm = float(np.clip(lf_ratio / 0.10, 0.0, 1.0))

    # SFM: mapear [0.2, 1.0] → [0, 1]
    sfm_norm = float(np.clip((spectral_flatness - 0.20) / 0.80, 0.0, 1.0))

    # VAN ya está más o menos en 0–1
    van_norm = float(np.clip(van_index, 0.0, 1.0))

    # -----------------------------
    # 6) FUSIÓN EN NOISE INDEX (lineal + sqrt)
    # -----------------------------
    noise_raw = (
        0.35 * hf_norm +
        0.35 * sfm_norm +
        0.20 * van_norm +
        0.10 * lf_norm
    )

    noise_raw = float(np.clip(noise_raw, 0.0, 1.0))

    # Compresión no lineal para separar pequeños valores
    noise_index = float(np.sqrt(noise_raw))

    # -----------------------------
    # 7) CATEGORIZACIÓN
    # -----------------------------
    if noise_index < 0.30:
        category = "LOW"
    elif noise_index < 0.50:
        category = "MEDIUM"
    elif noise_index < 0.70:
        category = "HIGH"
    else:
        category = "EXTREME"

    is_valid = True

    return {
        "noise_index": noise_index,
        "hf_ratio": float(hf_ratio),
        "lf_ratio": float(lf_ratio),
        "spectral_flatness": float(spectral_flatness),
        "van_index": float(van_index),
        "category": category,
        "is_valid": bool(is_valid),
        "flags": flags,
    }

# ----------------------------------------------------------------------
# 3. PIPELINE DE MÉTRICAS V10
# ----------------------------------------------------------------------

def compute_metrics_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    Pipeline completo de métricas para V10.
    Calcula todos los bloques + aplica penalización de ruido al SQI_struct.
    """

    if not _validate_fs(fs):
        return {
            "error": "INVALID_SAMPLING_RATE",
            "fs": fs,
            "window_samples": 0,
        }

    ecg = _ensure_1d(ecg_window)
    if ecg.size == 0:
        return {
            "error": "EMPTY_SIGNAL",
            "fs": fs,
            "window_samples": 0,
        }

    duration_sec = float(ecg.size / fs) if fs > 0 else 0.0

    # --- BLOQUES PRINCIPALES ---
    sqi_res = compute_sqi_v10(ecg, fs)
    lpm_res = compute_lpm_v10(ecg, fs, sqi=sqi_res.get("sqi", 1.0))
    df_res = compute_df_hz_v10(ecg, fs)
    spec_res = compute_spec_power_4_10(ecg, fs)
    amp_res = compute_amp_block_v10(ecg, fs)
    inst_res = compute_instability_van_v10(ecg, fs)
    sampen_res = compute_sampen_v10(ecg)
    edr_res = compute_edr_v10(ecg, fs)

    # --- NUEVO: ÍNDICE DE RUIDO ---
    noise_res = compute_noise_index_v10(ecg, fs)
    noise_index = float(noise_res.get("noise_index", 0.0))

    # --- PENALIZACIÓN DE SQI_STRUCT POR RUIDO ---
    sqi_struct_raw = float(sqi_res.get("sqi_struct_raw", sqi_res.get("sqi_struct", 0.0)))

    # factor de penalización (arrancamos con 1.0)
    NOISE_FACTOR = 1.0
    OFFSET = 0.15      # por debajo de 0.15 no castigamos
    GAIN   = 2.5       # cuánto crece la penalización con el ruido
    MAX_PEN = 0.80     # máximo 80% de castigo

    ni_eff = max(0.0, noise_index - OFFSET)          # quitar zona muerta LOW
    noise_penalty = float(np.clip(GAIN * ni_eff, 0.0, MAX_PEN))
    sqi_struct = sqi_struct_raw * (1.0 - noise_penalty)

    # Actualizamos el bloque SQI con el nuevo SQI_struct penalizado
    sqi_res["sqi_struct"] = sqi_struct_penalized
    sqi_res["sqi_struct_raw"] = sqi_struct_raw
    sqi_res["noise_penalty"] = noise_penalty

    # --- METADATA / VALIDEZ ---
    metadata = {
        "version": "1.0.0",
        "fs": float(fs),
        "window_samples": int(ecg.size),
        "duration_sec": duration_sec,
        "sqi_value": float(sqi_res.get("sqi", 0.0)),
        "sqi_struct": sqi_struct_penalized,
        "sqi_struct_raw": sqi_struct_raw,
        "noise_index": noise_index,
        "lpm_value": float(lpm_res.get("lpm", 0.0)),
        "rpm_value": float(edr_res.get("rpm", 0.0)),
    }

    validity_summary = {
        "sqi_valid": sqi_res.get("is_valid", False),
        "lpm_valid": lpm_res.get("is_valid", False),
        "edr_valid": edr_res.get("is_valid", False),
        "df_valid": df_res.get("is_valid_df", False),
        "spec_valid": spec_res.get("is_valid_spec", False),
        "amp_valid": amp_res.get("is_valid", False),
        "inst_valid": inst_res.get("is_valid", False),
        "sampen_valid": sampen_res.get("is_valid", False),
        # ruido casi siempre válido, pero lo metemos por completitud
        "noise_valid": noise_res.get("is_valid", True),
    }

    valid_count = sum(bool(v) for v in validity_summary.values())
    global_valid = valid_count >= 3

    return {
        "sqi": sqi_res,
        "lpm": lpm_res,
        "df": df_res,
        "spec": spec_res,
        "amp": amp_res,
        "instability": inst_res,
        "sampen": sampen_res,
        "edr": edr_res,
        "noise": noise_res,
        "metadata": metadata,
        "validity_summary": validity_summary,
        "global_valid": global_valid,
        "valid_metrics_count": valid_count,
    }

    # Añade debug en compute_metrics_v10:
    print(f"DEBUG: noise_index={noise_index:.3f}, "
        f"penalty={noise_penalty:.3f}, "
        f"sqi_struct_raw={sqi_struct_raw:.3f}, "
        f"sqi_struct={sqi_struct_penalized:.3f}")
