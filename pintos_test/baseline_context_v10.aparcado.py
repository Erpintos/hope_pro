# ==============================================================================
# 9. Baseline + Drift
# ==============================================================================

def compute_baseline_context_v10(
    ecg_window: np.ndarray,
    fs: float,
    min_valid_segments: int = 3,
    fallback_mode: str = "median",
) -> Dict[str, Any]:

    # -----------------------------
    # FLAGS (SIEMPRE LO PRIMERO)
    # -----------------------------
    flags: List[str] = []
    used_fallback = False

    # -----------------------------
    # DEFINICIÓN ÚNICA DE w
    # -----------------------------
    w = np.asarray(ecg_window, dtype=np.float32).reshape(-1)
    w = w[np.isfinite(w)]
    N = w.size

    if N == 0:
        flags.append("BASELINE_EMPTY_SIGNAL")
        return _empty_baseline_context_output(flags, used_fallback=False)

    # -----------------------------
    # NORMALIZACIÓN DE UNIDADES (µV → mV)
    # -----------------------------
    if np.nanmax(np.abs(w)) > 10.0:
        w = w * 0.001
        flags.append("BASELINE_UNIT_UV_CONVERTED")

    # ------------------------------------------------------------------
    # PARÁMETROS (calibración clínica estable – NO TOCAR)
    # ------------------------------------------------------------------
    N_SEGMENTS = 16
    MIN_SEG_SEC = 0.10
    IQR_THRESHOLD_MV = 0.25

    STABLE_WANDER_THRESH = 0.06
    JUMPY_WANDER_THRESH = 0.20

    STABLE_DRIFT_THRESH = 0.03
    STRONG_DRIFT_THRESH = 0.15

    MAX_OFFSET_STABLE_MV = 0.50
    RANGE_HIGH_THRESH_MV = 1.50

    ISO_BELT_MV = 0.25
    ASYM_HIGH = 3.0
    ASYM_LOW = 1.0 / 3.0

    # Límites físicos razonables
    MAX_ABS_LEVEL_MV = 5.0
    MAX_ABS_DRIFT_MV_S = 0.5
    MAX_WANDER_MV = 0.5

    flags: List[str] = []
    used_fallback = False

    # ------------------------------------------------------------------
    # 0) VALIDACIONES BÁSICAS
    # ------------------------------------------------------------------
    try:
        fs = float(fs)
        if fs <= 0:
            return _empty_baseline_context_output(["BASELINE_INVALID_FS"], False)
    except Exception:
        return _empty_baseline_context_output(["BASELINE_INVALID_FS"], False)

    w = np.asarray(ecg_window, dtype=np.float32).reshape(-1)
    w = w[np.isfinite(w)]
    N = w.size

    if N < int(fs * 2.0):
        return _empty_baseline_context_output(["BASELINE_WINDOW_TOO_SHORT"], False)

    # ------------------------------------------------------------------
    # 1) NORMALIZACIÓN DE UNIDADES (CRÍTICO)
    # Si parece μV → convertir a mV
    # ------------------------------------------------------------------
    if np.nanmax(np.abs(w)) > 20.0:  # >20 mV imposible → es μV
        w = w / 1000.0
        flags.append("BASELINE_UV_CONVERTED_TO_MV")

    # ------------------------------------------------------------------
    # 2) SEGMENTACIÓN
    # ------------------------------------------------------------------
    segment_len = N // N_SEGMENTS
    min_seg_len = max(16, int(MIN_SEG_SEC * fs))
    if segment_len < min_seg_len:
        return _empty_baseline_context_output(["BASELINE_SEGMENTS_TOO_SHORT"], False)

    def _collect_segments(iqr_thr: float):
        baselines, centers = [], []
        for k in range(N_SEGMENTS):
            a = k * segment_len
            b = N if k == N_SEGMENTS - 1 else (k + 1) * segment_len
            seg = w[a:b]
            if seg.size < min_seg_len:
                continue

            q25, q75 = np.percentile(seg, [25, 75])
            iqr = q75 - q25
            if iqr > iqr_thr:
                continue

            lower = q25 - 1.5 * iqr
            upper = q75 + 1.5 * iqr
            trimmed = seg[(seg >= lower) & (seg <= upper)]
            if trimmed.size < 0.5 * seg.size:
                continue

            baselines.append(float(np.median(trimmed)))
            centers.append(float(0.5 * (a + b)) / fs)

        return baselines, centers

    baselines, centers = _collect_segments(IQR_THRESHOLD_MV)
    seg_count = len(baselines)

    # Retry adaptativo
    if 0 < seg_count < min_valid_segments:
        baselines2, centers2 = _collect_segments(0.40)
        if len(baselines2) >= min_valid_segments:
            baselines, centers = baselines2, centers2
            seg_count = len(baselines)
            flags.append("BASELINE_ADAPTIVE_IQR_USED")

    # ------------------------------------------------------------------
    # 3) FALLBACK CONTINUO
    # ------------------------------------------------------------------
    if seg_count < min_valid_segments:
        used_fallback = True
        flags.append("BASELINE_FALLBACK")

        if fallback_mode == "lowpass":
            bl = _baseline_lowpass(w, fs)
        else:
            bl = _baseline_median(w, fs)
            if not np.all(np.isfinite(bl)):
                bl = _baseline_lowpass(w, fs)

        if not np.all(np.isfinite(bl)):
            return _empty_baseline_context_output(flags + ["BASELINE_FALLBACK_FAIL"], True)

        drift, c, wander = _linfit_slope(bl, fs)
        t_center = (len(bl) - 1) / (2.0 * fs)
        level = c + drift * t_center
        baseline_range = float(np.nanmax(bl) - np.nanmin(bl))

    else:
        b = np.asarray(baselines, dtype=np.float32)
        t = np.asarray(centers, dtype=np.float32)

        level = float(np.median(b))
        baseline_range = float(b.max() - b.min())

        if seg_count >= 2:
            t0 = t.mean()
            b0 = b.mean()
            denom = np.sum((t - t0) ** 2)
            drift = float(np.sum((t - t0) * (b - b0)) / denom) if denom > 0 else 0.0
            c = b0 - drift * t0
            wander = float(np.std(b - (drift * t + c), ddof=1))
        else:
            drift = 0.0
            wander = 0.0

    # ------------------------------------------------------------------
    # 4) SANITY CHECKS FÍSICOS
    # ------------------------------------------------------------------
    level_abs = abs(level)
    drift_abs = abs(drift)
    wander_abs = abs(wander)

    sane = (
        np.isfinite(level) and
        np.isfinite(drift) and
        np.isfinite(wander) and
        level_abs <= MAX_ABS_LEVEL_MV and
        drift_abs <= MAX_ABS_DRIFT_MV_S and
        wander_abs <= MAX_WANDER_MV
    )

    if not sane:
        flags.append("BASELINE_PHYSICALLY_INVALID")

    # ------------------------------------------------------------------
    # 5) TAG
    # ------------------------------------------------------------------
    baseline_tag = _tag_from_metrics(
        level_abs, drift_abs, wander_abs,
        STABLE_WANDER_THRESH, JUMPY_WANDER_THRESH,
        STABLE_DRIFT_THRESH, STRONG_DRIFT_THRESH,
        MAX_OFFSET_STABLE_MV
    )

    # ------------------------------------------------------------------
    # 6) OUTPUT
    # ------------------------------------------------------------------
    return {
        "baseline_level_mv": float(f"{level:.4f}"),
        "baseline_drift_mv_s": float(f"{drift:.4f}"),
        "baseline_wander_mv": float(f"{wander:.4f}"),
        "baseline_tag": baseline_tag,
        "is_valid": bool(sane),
        "flags": sorted(set(flags)),
        "used_fallback": bool(used_fallback),
    }


# ==============================================================================
# HELPERS (OBLIGATORIOS)
# ==============================================================================

def _baseline_lowpass(x: np.ndarray, fs: float, cutoff_hz: float = 0.5, order: int = 2) -> np.ndarray:
    from scipy.signal import butter, filtfilt  # <- IMPORT AQUÍ, SIEMPRE DISPONIBLE EN EL WORKER
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size < int(fs):
        return np.full_like(x, np.nan)

    nyq = 0.5 * fs
    wc = max(1e-4, min(cutoff_hz / nyq, 0.99))
    b, a = butter(order, wc, btype="low")
    try:
        return filtfilt(b, a, x).astype(np.float32)
    except Exception:
        return np.full_like(x, np.nan)


def _baseline_median(x, fs, win_sec=0.8):
    n = x.size
    w = int(round(win_sec * fs))
    if w % 2 == 0:
        w += 1
    if n < w:
        return np.full_like(x, np.nan)

    pad = w // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    med = np.array([np.median(xp[i:i+w]) for i in range(n)], dtype=np.float32)

    k = max(3, int(round(0.25 * fs)))
    if k % 2 == 0:
        k += 1
    return np.convolve(med, np.ones(k)/k, mode="same").astype(np.float32)


def _linfit_slope(y, fs):
    t = np.arange(len(y)) / fs
    t0 = t.mean()
    y0 = y.mean()
    denom = np.sum((t - t0)**2)
    if denom <= 1e-12:
        return 0.0, y0, 0.0
    drift = np.sum((t - t0) * (y - y0)) / denom
    c = y0 - drift * t0
    wander = float(np.std(y - (drift*t + c), ddof=1))
    return float(drift), float(c), wander


def _tag_from_metrics(level_abs, drift_abs, wander_abs,
                      STABLE_WANDER_THRESH, JUMPY_WANDER_THRESH,
                      STABLE_DRIFT_THRESH, STRONG_DRIFT_THRESH,
                      MAX_OFFSET_STABLE_MV):
    if wander_abs >= JUMPY_WANDER_THRESH:
        return "jumpy"
    if drift_abs >= STRONG_DRIFT_THRESH:
        return "strong_drift"
    if STABLE_DRIFT_THRESH <= drift_abs < STRONG_DRIFT_THRESH:
        return "slow_drift"
    if wander_abs < STABLE_WANDER_THRESH and drift_abs < STABLE_DRIFT_THRESH and level_abs < MAX_OFFSET_STABLE_MV:
        return "stable"
    return "acceptable"


def _empty_baseline_context_output(flags, used_fallback):
    return {
        "baseline_level_mv": float("nan"),
        "baseline_drift_mv_s": float("nan"),
        "baseline_wander_mv": float("nan"),
        "baseline_tag": "unknown",
        "is_valid": False,
        "flags": flags,
        "used_fallback": bool(used_fallback),
    }


"baseline_level_mv": float(baseline_res.get("baseline_level_mv", 0.0)),
        "baseline_tag": str(baseline_res.get("baseline_tag", "unknown")),


"baseline_valid": baseline_res.get("is_valid", False),

 "baseline": baseline_res,

 def compute_baseline_context(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """
        Devuelve baseline_level_mv, baseline_drift_mv_s, baseline_wander_mv,
        baseline_tag, is_valid y flags para una ventana.
        """
        return compute_baseline_context_v10(ecg_window, self.fs)

        # 🔹 NUEVO: Baseline / drift / wander de la línea isoeléctrica
    baseline_res = compute_baseline_context_v10(ecg, fs)