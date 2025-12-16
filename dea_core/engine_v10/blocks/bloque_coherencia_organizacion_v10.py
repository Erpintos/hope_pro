# ==============================================================================
# BLOQUE COHERENCIA / ORGANIZACIÓN V10.1
# - Base: morfología (corr), RR regularidad, amplitud regularidad
# - Mejoras:
#   (1) Clusters morfológicos (k-means numpy)
#   (2) Coherencia espectral por subventanas (estabilidad)
#   (3) Entropía condicional RR (predictibilidad)
# - NO decide shock: devuelve score + flags + detalles
# ==============================================================================

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import numpy as np


# ============================================================
# Utils
# ============================================================
def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _safe_cv(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return 1.0
    m = float(np.mean(x))
    s = float(np.std(x))
    if m <= 1e-9:
        return 1.0
    return float(s / m)


def _robust_zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) + 1e-9
    return (v - med) / (1.4826 * mad)


def _normalize_snip(s: np.ndarray) -> np.ndarray:
    x = np.asarray(s, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return x
    z = _robust_zscore(x)
    x = np.clip(z, -6.0, 6.0)
    x = x - np.mean(x)
    n = float(np.linalg.norm(x)) + 1e-9
    return x / n


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size != b.size or a.size < 10:
        return 0.0
    return float(np.dot(a, b))  # ya normalizados L2


def _median_consecutive_corr(snips_norm: List[np.ndarray]) -> float:
    if len(snips_norm) < 3:
        return 0.0
    cs = [_corr(snips_norm[i], snips_norm[i + 1]) for i in range(len(snips_norm) - 1)]
    return float(np.median(cs)) if cs else 0.0


def _extract_snips(ecg: np.ndarray, peaks: List[int], fs: float, win_ms: float = 200.0) -> Tuple[List[np.ndarray], List[int]]:
    w = np.asarray(ecg, dtype=float).flatten()
    n = w.size
    half = int(round((win_ms / 1000.0) * fs / 2.0))
    half = max(5, half)

    snips = []
    used = []
    for p in peaks:
        p = int(p)
        a = p - half
        b = p + half
        if a < 0 or b >= n:
            continue
        seg = w[a:b]
        if np.isfinite(seg).all() and seg.size == 2 * half:
            snips.append(seg.copy())
            used.append(p)
    return snips, used


# ============================================================
# Mejora 1: Clusters morfológicos (k-means numpy)
# ============================================================
def _kmeans_numpy(X: np.ndarray, k: int, iters: int = 25, seed: int = 7) -> Tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]

    if n <= k:
        labels = np.arange(n) % k
        centers = np.zeros((k, X.shape[1]), dtype=float)
        for i in range(k):
            pts = X[labels == i]
            centers[i] = np.mean(pts, axis=0) if pts.size else 0.0
        inertia = float(np.sum((X - centers[labels]) ** 2))
        return labels, centers, inertia

    idx = rng.choice(n, size=k, replace=False)
    centers = X[idx].copy()

    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)  # (n,k)
        new_labels = np.argmin(d2, axis=1)
        if np.all(new_labels == labels):
            break
        labels = new_labels
        for j in range(k):
            pts = X[labels == j]
            if pts.shape[0] > 0:
                centers[j] = np.mean(pts, axis=0)

    inertia = float(np.sum(((X - centers[labels]) ** 2)))
    return labels, centers, inertia


def _morphological_clusters(snips_norm: List[np.ndarray], max_k: int = 3) -> Dict[str, Any]:
    if len(snips_norm) < 6:
        return {
            "k_best": 1,
            "cluster_fracs": [],
            "pattern_cluster": "UNDETERMINED",
            "flags": ["ORG_CLUSTER_TOO_FEW_SNIPS"],
        }

    X = np.stack(snips_norm, axis=0)

    best = {"k": 1, "labels": None, "inertia": np.inf}
    for k in range(1, max_k + 1):
        labels, _, inertia = _kmeans_numpy(X, k=k, iters=30, seed=7 + k)
        if inertia < best["inertia"]:
            best = {"k": k, "labels": labels, "inertia": inertia}

    k_best = int(best["k"])
    labels = best["labels"]
    counts = np.bincount(labels, minlength=k_best).astype(float)
    fracs = (counts / (counts.sum() + 1e-9)).tolist()
    fracs_sorted = sorted(fracs, reverse=True)

    flags = []
    pattern = "UNDETERMINED"

    if fracs_sorted[0] >= 0.80:
        pattern = "MONOMORPHIC"
        flags.append("ORG_CLUSTER_MONOMORPHIC")
    elif k_best >= 2:
        if k_best == 2:
            f0 = fracs_sorted[0]
            if 0.35 <= f0 <= 0.65:
                pattern = "BIGEMINY_LIKE"
                flags.append("ORG_CLUSTER_BIMODAL_BALANCED")
            else:
                pattern = "POLYMORPHIC"
                flags.append("ORG_CLUSTER_BIMODAL_UNBALANCED")
        else:
            if fracs_sorted[0] < 0.70:
                pattern = "POLYMORPHIC"
                flags.append("ORG_CLUSTER_TRIMODAL_NO_DOMINANT")
            else:
                pattern = "POLYMORPHIC"
                flags.append("ORG_CLUSTER_TRIMODAL_DOMINANT")

    return {
        "k_best": k_best,
        "cluster_fracs": fracs,
        "pattern_cluster": pattern,
        "flags": flags,
    }


# ============================================================
# Mejora 2: coherencia espectral por subventanas
# ============================================================
def _welch_peak_freq_and_bandpower(x: np.ndarray, fs: float, f_lo: float, f_hi: float) -> Tuple[float, float, float]:
    w = np.asarray(x, dtype=float)
    w = w[np.isfinite(w)]
    if w.size < int(fs * 1.0):
        return np.nan, 0.0, 0.0

    w = w - np.mean(w)
    n = w.size
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / max(n - 1, 1))
    wv = w * win

    spec = np.fft.rfft(wv)
    psd = (np.abs(spec) ** 2) / (n + 1e-9)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    total_power = float(np.sum(psd[total_mask])) if np.any(total_mask) else 0.0

    band_mask = (freqs >= f_lo) & (freqs <= f_hi)
    band_power = float(np.sum(psd[band_mask])) if np.any(band_mask) else 0.0

    peak_mask = (freqs >= 0.5) & (freqs <= 12.0)
    if not np.any(peak_mask) or np.sum(psd[peak_mask]) <= 0:
        return np.nan, band_power, total_power

    i = int(np.argmax(psd[peak_mask]))
    peak_hz = float(freqs[peak_mask][i])
    return peak_hz, band_power, total_power


def _spectral_coherence_stability(ecg: np.ndarray, fs: float, n_sub: int = 5) -> Dict[str, Any]:
    w = np.asarray(ecg, dtype=float).flatten()
    n = w.size
    if n < int(fs * 6.0):
        return {"is_valid": False, "peak_hz_std": np.nan, "fv_ratio_cv": np.nan, "score_spec_coherence": 0.0,
                "flags": ["ORG_SPEC_WINDOW_TOO_SHORT"]}

    sub_len = n // n_sub
    if sub_len < int(fs * 1.2):
        return {"is_valid": False, "peak_hz_std": np.nan, "fv_ratio_cv": np.nan, "score_spec_coherence": 0.0,
                "flags": ["ORG_SPEC_SUBWINDOW_TOO_SHORT"]}

    peaks = []
    ratios = []
    for i in range(n_sub):
        a = i * sub_len
        b = (i + 1) * sub_len if i < n_sub - 1 else n
        seg = w[a:b]
        peak_hz, bp_fv, bp_tot = _welch_peak_freq_and_bandpower(seg, fs, 3.5, 8.0)
        if np.isfinite(peak_hz) and bp_tot > 1e-9:
            peaks.append(peak_hz)
            ratios.append(bp_fv / (bp_tot + 1e-9))

    if len(peaks) < 3:
        return {"is_valid": False, "peak_hz_std": np.nan, "fv_ratio_cv": np.nan, "score_spec_coherence": 0.0,
                "flags": ["ORG_SPEC_NOT_ENOUGH_VALID_SUBWINDOWS"]}

    peaks = np.array(peaks, dtype=float)
    ratios = np.array(ratios, dtype=float)

    peak_std = float(np.std(peaks))
    ratio_cv = _safe_cv(ratios)

    peak_good = _clamp(1.0 - (peak_std - 0.5) / 1.0, 0.0, 1.0)
    ratio_good = _clamp(1.0 - (ratio_cv - 0.25) / 0.35, 0.0, 1.0)

    score01 = 0.6 * peak_good + 0.4 * ratio_good
    score = float((score01 - 0.5) * 2.0)  # -1..+1

    flags = []
    if peak_std > 1.8:
        flags.append("ORG_SPEC_PEAK_UNSTABLE")
    if ratio_cv > 0.7:
        flags.append("ORG_SPEC_RATIO_UNSTABLE")

    return {
        "is_valid": True,
        "peak_hz_std": peak_std,
        "fv_ratio_cv": float(ratio_cv),
        "score_spec_coherence": float(_clamp(score, -1.0, 1.0)),
        "flags": flags,
    }


# ============================================================
# Mejora 3: entropía condicional RR
# ============================================================
def _conditional_entropy_rr(rr_s: np.ndarray, n_bins: int = 12) -> float:
    rr = np.asarray(rr_s, dtype=float)
    rr = rr[np.isfinite(rr)]
    if rr.size < 8:
        return 1.0

    lo = float(np.percentile(rr, 5))
    hi = float(np.percentile(rr, 95))
    if hi <= lo + 1e-6:
        return 0.0

    rr_clip = np.clip(rr, lo, hi)
    bins = np.linspace(lo, hi, n_bins + 1)
    sym = np.digitize(rr_clip, bins) - 1
    sym = np.clip(sym, 0, n_bins - 1).astype(int)

    x = sym[:-1]
    y = sym[1:]

    joint = np.zeros((n_bins, n_bins), dtype=float)
    for i in range(x.size):
        joint[x[i], y[i]] += 1.0

    joint_sum = float(np.sum(joint)) + 1e-12
    pxy = joint / joint_sum
    px = np.sum(pxy, axis=1, keepdims=True) + 1e-12

    py_given_x = pxy / px
    mask = pxy > 0
    H = -float(np.sum(pxy[mask] * np.log(py_given_x[mask] + 1e-12)))

    Hmax = float(np.log(n_bins))
    if Hmax <= 1e-12:
        return 1.0
    return float(_clamp(H / Hmax, 0.0, 1.0))


# ============================================================
# BLOQUE PRINCIPAL
# ============================================================
def bloque_organizacion_v10_1(
    ecg_window: np.ndarray,
    fs: float,
    peaks_indices: List[int],
    twave_res: Optional[Dict[str, Any]] = None,
    win_ms_snip: float = 200.0,
) -> Dict[str, Any]:
    flags: List[str] = []

    w = np.asarray(ecg_window, dtype=float).flatten()
    if w.size < int(fs * 2.0) or not np.isfinite(w).any():
        return {"organization_score": 0.0, "is_organized": False, "dominant_pattern": "UNDETERMINED",
                "confidence": 0.0, "flags": ["ORG_INVALID_SIGNAL"], "details": {}}

    peaks = list(peaks_indices or [])
    if twave_res and twave_res.get("suspicion_double_count", False):
        pf = twave_res.get("peaks_filtered", None)
        if isinstance(pf, (list, tuple)) and len(pf) >= 3:
            peaks = list(map(int, pf))
            flags.append("ORG_USING_TWAVE_FILTERED_PEAKS")

    peaks = sorted([int(p) for p in peaks if 0 <= int(p) < w.size])
    if len(peaks) < 4:
        return {"organization_score": 0.0, "is_organized": False, "dominant_pattern": "UNDETERMINED",
                "confidence": 10.0, "flags": ["ORG_TOO_FEW_PEAKS"], "details": {"n_peaks": int(len(peaks))}}

    rr_s = np.diff(np.array(peaks, dtype=float)) / float(fs)
    rr_s = rr_s[(rr_s >= 0.20) & (rr_s <= 2.00)]
    if rr_s.size < 3:
        flags.append("ORG_RR_INVALID")
        rr_cv = 1.0
        rr_ent = 1.0
    else:
        rr_cv = _safe_cv(rr_s)
        rr_ent = _conditional_entropy_rr(rr_s, n_bins=12)

    rr_good_cv = _clamp(1.0 - (rr_cv / 0.35), 0.0, 1.0)
    rr_good_ent = _clamp(1.0 - rr_ent, 0.0, 1.0)
    rr_good = 0.70 * rr_good_cv + 0.30 * rr_good_ent

    snips, _ = _extract_snips(w, peaks, fs, win_ms=win_ms_snip)
    if len(snips) < 5:
        flags.append("ORG_TOO_FEW_SNIPS")
        morph_consistency = 0.0
        corr_med = 0.0
        cluster_info = {"k_best": 1, "cluster_fracs": [], "pattern_cluster": "UNDETERMINED",
                        "flags": ["ORG_CLUSTER_TOO_FEW_SNIPS"]}
    else:
        snips_norm = [_normalize_snip(s) for s in snips]
        corr_med = _median_consecutive_corr(snips_norm)
        morph_consistency = (corr_med + 1.0) / 2.0
        cluster_info = _morphological_clusters(snips_norm, max_k=3)
        for f in cluster_info.get("flags", []):
            if f not in flags:
                flags.append(f)

    corr_good = _clamp((morph_consistency - 0.45) / 0.55, 0.0, 1.0)

    peak_amps = np.abs(w[np.array(peaks, dtype=int)])
    peak_amps = peak_amps[np.isfinite(peak_amps)]
    amp_cv = _safe_cv(peak_amps) if peak_amps.size >= 4 else 1.0
    amp_good = _clamp(1.0 - (amp_cv / 0.40), 0.0, 1.0)

    org01_base = (0.45 * corr_good) + (0.30 * rr_good) + (0.25 * amp_good)

    spec = _spectral_coherence_stability(w, fs, n_sub=5)
    for f in spec.get("flags", []):
        if f not in flags:
            flags.append(f)

    spec_bonus01 = 0.5 + 0.5 * float(spec.get("score_spec_coherence", 0.0))
    org01 = (0.85 * org01_base) + (0.15 * spec_bonus01)

    organization_score = float(_clamp((org01 - 0.5) * 6.0, -3.0, 3.0))

    if org01 >= 0.70:
        dominant_pattern = "ORGANIZED"
        is_organized = True
    elif org01 <= 0.35:
        dominant_pattern = "CHAOTIC"
        is_organized = False
    else:
        dominant_pattern = "UNDETERMINED"
        is_organized = False

    pattern_cluster = cluster_info.get("pattern_cluster", "UNDETERMINED")
    if pattern_cluster == "MONOMORPHIC":
        flags.append("ORG_PATTERN_MONOMORPHIC")
    elif pattern_cluster == "BIGEMINY_LIKE":
        flags.append("ORG_PATTERN_BIGEMINY_LIKE")
    elif pattern_cluster == "POLYMORPHIC":
        flags.append("ORG_PATTERN_POLYMORPHIC")

    n_pk = len(peaks)
    n_sn = len(snips)
    qty = _clamp(min(n_pk / 10.0, 1.0) * 0.6 + min(n_sn / 10.0, 1.0) * 0.4, 0.0, 1.0)

    qual = 0.0
    qual += 0.45 * morph_consistency
    qual += 0.30 * _clamp(1.0 - rr_cv, 0.0, 1.0)
    qual += 0.25 * _clamp(1.0 - amp_cv, 0.0, 1.0)
    qual = _clamp(qual, 0.0, 1.0)

    conf = 100.0 * _clamp(0.55 * qty + 0.45 * qual, 0.0, 1.0)
    if rr_s.size < 3:
        conf = min(conf, 40.0)
    if not spec.get("is_valid", False):
        conf = min(conf, 85.0)

    confidence = float(_clamp(conf, 0.0, 100.0))

    return {
        "organization_score": float(organization_score),
        "is_organized": bool(is_organized),
        "dominant_pattern": dominant_pattern,
        "confidence": float(confidence),
        "flags": flags,
        "details": {
            "org01": float(org01),
            "org01_base": float(org01_base),
            "morph_consistency_01": float(morph_consistency),
            "corr_median_consecutive": float(corr_med),
            "rr_cv": float(rr_cv),
            "rr_cond_entropy_01": float(rr_ent),
            "amp_cv": float(amp_cv),
            "spectral": {
                "is_valid": bool(spec.get("is_valid", False)),
                "peak_hz_std": float(spec.get("peak_hz_std", np.nan)),
                "fv_ratio_cv": float(spec.get("fv_ratio_cv", np.nan)),
                "score_spec_coherence": float(spec.get("score_spec_coherence", 0.0)),
            },
            "clusters": {
                "k_best": int(cluster_info.get("k_best", 1)),
                "cluster_fracs": cluster_info.get("cluster_fracs", []),
                "pattern_cluster": pattern_cluster,
            },
            "counts": {
                "n_peaks_input": int(len(peaks_indices or [])),
                "n_peaks_used": int(len(peaks)),
                "n_snips": int(len(snips)),
            },
        },
    }


# Wrapper CANÓNICO (tu nombre de fichero)
def bloque_coherencia_organizacion_v10(
    ecg_window: np.ndarray,
    fs: float,
    peaks_indices: List[int],
    twave_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return bloque_organizacion_v10_1(
        ecg_window=ecg_window,
        fs=fs,
        peaks_indices=peaks_indices,
        twave_res=twave_res,
    )