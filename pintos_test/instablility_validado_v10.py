
# ==============================================================================
# 6. INSTABILITY (VAN)
# ==============================================================================

def compute_instability_van_v10(ecg_window: np.ndarray,
                                fs: float,
                                segment_duration_sec: float = 1.0) -> Dict[str, Any]:
    flags: List[str] = []
    if not _validate_fs(fs):
        flags.append("INST_INVALID_FS")
        return _empty_inst_output(flags, segment_duration_sec)

    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    min_segments = 3
    min_samples = int(fs * segment_duration_sec * min_segments)
    if w.size < min_samples:
        flags.append("INST_NOT_ENOUGH_SAMPLES")
        return _empty_inst_output(flags, segment_duration_sec)

    seg_len = int(fs * segment_duration_sec)
    n_segments = w.size // seg_len
    if n_segments < min_segments:
        flags.append("INST_NOT_ENOUGH_SEGMENTS")
        return _empty_inst_output(flags, segment_duration_sec)

    segment_amps: List[float] = []
    for i in range(n_segments):
        start_idx = i * seg_len
        end_idx = min((i + 1) * seg_len, w.size)
        seg = w[start_idx:end_idx]
        if seg.size < int(0.8 * seg_len):
            continue
        try:
            p5 = np.percentile(seg, 5.0)
            p95 = np.percentile(seg, 95.0)
            amp = max(0.0, p95 - p5)
            segment_amps.append(float(amp))
        except Exception:
            continue

    segment_amps_arr = np.asarray(segment_amps, dtype=float)
    if segment_amps_arr.size < min_segments:
        flags.append("INST_SEGMENT_EXTRACTION_FAILED")
        return _empty_inst_output(flags, segment_duration_sec)

    mean_amp = float(np.mean(segment_amps_arr))
    std_amp = float(np.std(segment_amps_arr))

    if mean_amp < 0.005:
        flags.append("INST_LOW_MEAN_AMPLITUDE")
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": round(mean_amp, 4),
            "std_segment_amp_mv": round(std_amp, 4),
            "segment_count": int(segment_amps_arr.size),
            "segment_duration_sec": float(segment_duration_sec),
            "is_valid": False,
            "flags": flags,
        }

    van_index = std_amp / mean_amp if mean_amp > 0 else 0.0
    if not np.isfinite(van_index):
        van_index = 0.0
        flags.append("INST_VAN_NON_FINITE")

    if van_index > 1.5:
        flags.append("INST_VAN_EXTREME_NUMERIC")
    elif van_index > 0.8:
        flags.append("INST_VAN_HIGH")

    return {
        "van_index": round(float(van_index), 4),
        "mean_segment_amp_mv": round(mean_amp, 4),
        "std_segment_amp_mv": round(std_amp, 4),
        "segment_count": int(segment_amps_arr.size),
        "segment_duration_sec": float(segment_duration_sec),
        "is_valid": True,
        "flags": flags,
    }

