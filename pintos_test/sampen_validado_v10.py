
# ==============================================================================
# 7. SAMPEN
# ==============================================================================

def compute_sampen_v10(ecg_window: np.ndarray,
                       m: int = 2,
                       r_factor: float = 0.20,
                       min_points: int = 200,
                       max_points: int = 500) -> Dict[str, Any]:
    flags: List[str] = []
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]
    N = w.size
    if N < min_points:
        flags.append(f"SAMPEN_TOO_FEW_POINTS_{N}")
        return _empty_sampen_output(flags, m, r_factor)

    if N > max_points:
        step = max(1, N // max_points)
        w = w[::step]
        N = w.size
        flags.append("SAMPEN_DOWNSAMPLED")

    median_val = float(np.median(w))
    w_centered = w - median_val
    sigma = float(np.std(w_centered, ddof=0))

    if sigma < 0.01:
        flags.append("SAMPEN_LOW_VARIANCE")
        return _empty_sampen_output(flags, m, r_factor)

    w_norm = w_centered / sigma
    r = float(r_factor)

    if N - m <= 1:
        flags.append("SAMPEN_TOO_FEW_TEMPLATES")
        return _empty_sampen_output(flags, m, r_factor)

    count_m = 0
    count_m1 = 0
    n_templates = N - m

    for i in range(n_templates - 1):
        templ_i = w_norm[i:i + m + 1]
        for j in range(i + 1, n_templates):
            templ_j = w_norm[j:j + m + 1]
            diff_m = np.max(np.abs(templ_i[:m] - templ_j[:m]))
            if diff_m <= r:
                count_m += 1
                diff_m1 = max(diff_m, abs(templ_i[m] - templ_j[m]))
                if diff_m1 <= r:
                    count_m1 += 1

    total_pairs = n_templates * (n_templates - 1) / 2.0
    if total_pairs <= 0 or count_m == 0:
        flags.append("SAMPEN_INSUFFICIENT_MATCHES")
        return _empty_sampen_output(flags, m, r_factor)

    Bm = count_m / total_pairs
    Bm1 = count_m1 / total_pairs
    epsilon = 1e-10
    ratio = max(Bm1, epsilon) / max(Bm, epsilon)
    sampen_raw = -np.log(ratio)

    if not np.isfinite(sampen_raw):
        flags.append("SAMPEN_NON_FINITE_RESULT")
        sampen_clipped = 0.0
        is_valid = False
    else:
        if sampen_raw < 0.0:
            sampen_raw = 0.0
        if sampen_raw > 3.0:
            flags.append("SAMPEN_CLIPPED_HIGH")
            sampen_raw = 3.0
        sampen_clipped = float(sampen_raw)
        is_valid = True

    return {
        "sampen": round(sampen_clipped, 4),
        "m": m,
        "r": r,
        "n_points": N,
        "sigma_input_mv": round(sigma, 4),
        "norm_method": "median_zscore",
        "matches_m": count_m,
        "matches_m1": count_m1,
        "is_valid": is_valid,
        "flags": flags,
    }
