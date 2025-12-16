# ==============================================================================
# 4. SPEC_POWER 4–10 Hz
# ==============================================================================

def compute_spec_power_4_10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    flags: List[str] = []
    if not _validate_fs(fs):
        flags.append("SPEC_INVALID_FS")
        return _empty_spec_output(flags)

    w = _ensure_1d(ecg_window)
    if w.size < int(fs):
        flags.append("SPEC_WINDOW_TOO_SHORT")
        return _empty_spec_output(flags)

    w_centered = w - np.median(w)
    try:
        nperseg = min(w_centered.size, int(2.0 * fs))
        nperseg = max(nperseg, 8)
        f, pxx = welch(
            w_centered,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
    except Exception:
        flags.append("SPEC_WELCH_ERROR")
        return _empty_spec_output(flags)

    mask_total = (f >= 0.5) & (f <= 30.0)
    if not np.any(mask_total):
        flags.append("SPEC_NO_TOTAL_BAND")
        return _empty_spec_output(flags)

    f_total = f[mask_total]
    p_total = pxx[mask_total]
    band_power_total = float(np.trapz(p_total, f_total))

    if band_power_total <= 0 or not np.isfinite(band_power_total):
        flags.append("SPEC_ZERO_TOTAL_POWER")
        return _empty_spec_output(flags)

    mask_fv = (f >= 4.0) & (f <= 10.0)
    if np.any(mask_fv):
        f_fv = f[mask_fv]
        p_fv = pxx[mask_fv]
        band_power_fv = float(np.trapz(p_fv, f_fv))
    else:
        band_power_fv = 0.0
        flags.append("SPEC_NO_FV_BAND")

    spec_ratio = (band_power_fv / band_power_total) * 100.0 if band_power_total > 0 else 0.0
    spec_ratio = float(np.clip(spec_ratio, 0.0, 100.0))

    if spec_ratio > 90.0:
        flags.append("SPEC_POWER_VERY_HIGH")
    elif spec_ratio > 50.0:
        flags.append("SPEC_POWER_HIGH")
    elif spec_ratio < 10.0:
        flags.append("SPEC_POWER_VERY_LOW")

    is_valid_spec = band_power_total > 1e-6 and w.size >= int(0.5 * fs)

    return {
        "spec_power_4_10": float(round(spec_ratio, 1)),
        "band_power_total": float(band_power_total),
        "band_power_fv": float(band_power_fv),
        "is_valid_spec": bool(is_valid_spec),
        "flags": flags,
    }

