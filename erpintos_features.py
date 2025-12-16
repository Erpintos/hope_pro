import numpy as np
import pandas as pd


def closest_peak_distance(sample_idx: int, peak_indices: np.ndarray, fs: float) -> tuple[int, float]:
    """
    Devuelve (dist_samples, dist_ms) al pico más cercano en peak_indices.
    Si no hay picos, devuelve (None, None).
    """
    if peak_indices is None or len(peak_indices) == 0:
        return None, None

    j = np.argmin(np.abs(peak_indices - sample_idx))
    dist_samples = int(peak_indices[j] - sample_idx)
    dist_ms = dist_samples * 1000.0 / fs
    return dist_samples, dist_ms


def compute_rr_features(sample_idx: int, ann_beats: np.ndarray, fs: float) -> dict:
    """
    ann_beats: índices de latidos verdaderos (anotaciones MIT-BIH) en samples.
    Devuelve características de RR alrededor del latido real más cercano ANTES de sample_idx.
    """
    out = {
        "rr_prev_ms": None,
        "rr_next_ms": None,
        "rr_ratio": None,
        "instant_hr_bpm": None
    }
    if ann_beats is None or len(ann_beats) == 0:
        return out

    # latido real previo
    prev_indices = ann_beats[ann_beats <= sample_idx]
    next_indices = ann_beats[ann_beats > sample_idx]

    if len(prev_indices) == 0:
        # todavía no hay latidos previos
        return out

    prev_beat = prev_indices[-1]

    # RR previo
    prev_prev_indices = ann_beats[ann_beats < prev_beat]
    if len(prev_prev_indices) > 0:
        rr_prev_samples = prev_beat - prev_prev_indices[-1]
        out["rr_prev_ms"] = rr_prev_samples * 1000.0 / fs

    # RR siguiente
    if len(next_indices) > 0:
        next_beat = next_indices[0]
        rr_next_samples = next_beat - prev_beat
        out["rr_next_ms"] = rr_next_samples * 1000.0 / fs

    # ratio
    if out["rr_prev_ms"] is not None and out["rr_next_ms"] is not None and out["rr_next_ms"] > 0:
        out["rr_ratio"] = out["rr_prev_ms"] / out["rr_next_ms"]

    # HR instantánea en el latido previo
    if out["rr_prev_ms"] is not None and out["rr_prev_ms"] > 0:
        out["instant_hr_bpm"] = 60000.0 / out["rr_prev_ms"]

    return out


def window_indices(center_idx: int, half_window_ms: float, fs: float, n_samples: int) -> tuple[int, int]:
    """
    Devuelve (start, end) de una ventana centrada en center_idx.
    half_window_ms: mitad de la ventana en ms.
    """
    half_win_samples = int(round(half_window_ms * fs / 1000.0))
    start = max(0, center_idx - half_win_samples)
    end = min(n_samples, center_idx + half_win_samples + 1)
    return start, end


def compute_qrs_features(signal: np.ndarray, sample_idx: int, fs: float) -> dict:
    """
    Ventana ±40 ms alrededor de sample_idx.
    """
    n_samples = len(signal)
    start, end = window_indices(sample_idx, half_window_ms=40.0, fs=fs, n_samples=n_samples)
    seg = signal[start:end]

    if seg.size == 0:
        return {
            "qrs_energy_pm40": None,
            "qrs_abs_sum_pm40": None,
            "qrs_max_amp": None,
            "qrs_min_amp": None,
            "qrs_peak_to_peak": None,
            "qrs_slope_max": None,
            "qrs_width_est_ms": None
        }

    qrs_energy = float(np.sum(seg ** 2))
    qrs_abs_sum = float(np.sum(np.abs(seg)))
    qrs_max = float(np.max(seg))
    qrs_min = float(np.min(seg))
    p2p = qrs_max - qrs_min

    # derivada simple
    deriv = np.diff(seg)
    slope_max = float(np.max(np.abs(deriv))) if deriv.size > 0 else None

    # estimar anchura a 50% del pico (muy burdo)
    peak_val = qrs_max
    thr = peak_val * 0.5
    above = np.where(seg >= thr)[0]
    if above.size > 0:
        width_samples = above[-1] - above[0] + 1
        width_ms = width_samples * 1000.0 / fs
    else:
        width_ms = None

    return {
        "qrs_energy_pm40": qrs_energy,
        "qrs_abs_sum_pm40": qrs_abs_sum,
        "qrs_max_amp": qrs_max,
        "qrs_min_amp": qrs_min,
        "qrs_peak_to_peak": p2p,
        "qrs_slope_max": slope_max,
        "qrs_width_est_ms": width_ms,
    }


def get_sqi_features(sample_idx: int, sqi_array: np.ndarray, fs: float) -> dict:
    """
    sqi_array: serie por muestra (0..1 o lo que uses).
    Hacemos media local ±250 ms.
    """
    if sqi_array is None:
        return {
            "sqi_local_pm250": None,
            "sqi_local_good": None
        }

    n_samples = len(sqi_array)
    start, end = window_indices(sample_idx, half_window_ms=250.0, fs=fs, n_samples=n_samples)
    seg = sqi_array[start:end]
    if seg.size == 0:
        return {
            "sqi_local_pm250": None,
            "sqi_local_good": None
        }

    sqi_local = float(np.mean(seg))
    sqi_local_good = int(sqi_local >= 0.8)  # umbral configurable

    return {
        "sqi_local_pm250": sqi_local,
        "sqi_local_good": sqi_local_good
    }


def build_feature_row(
    record_id: str,
    sample_idx: int,
    fs: float,
    signal: np.ndarray,
    ann_beats: np.ndarray,
    peaks_mmd: np.ndarray,
    env_mmd: np.ndarray,
    peaks_dmac: np.ndarray,
    env_dmac: np.ndarray,
    peaks_neurokit: np.ndarray,
    peaks_gilbert: np.ndarray,
    peaks_christov: np.ndarray,
    sqi_array: np.ndarray,
    label_tolerance_ms: float = 50.0
) -> dict:
    """
    Construye un diccionario con todas las features para un candidato (sample_idx).
    """

    # --- A) RR / ritmo ---
    rr_feats = compute_rr_features(sample_idx, ann_beats, fs)

    # --- B) Morfología QRS / derivada ---
    qrs_feats = compute_qrs_features(signal, sample_idx, fs)

    # --- C) MMDLite ---
    mmd_fires = 0
    mmd_env_max = None
    mmd_num_peaks_last_300ms = None

    if peaks_mmd is not None and len(peaks_mmd) > 0:
        _, dist_ms_mmd = closest_peak_distance(sample_idx, peaks_mmd, fs)
        if dist_ms_mmd is not None and abs(dist_ms_mmd) <= 40.0:  # ventana +/-40 ms
            mmd_fires = 1

        # ventana ±40 ms sobre la envolvente MMD
        start_mmd, end_mmd = window_indices(sample_idx, 40.0, fs, len(env_mmd))
        seg_mmd = env_mmd[start_mmd:end_mmd]
        if seg_mmd.size > 0:
            mmd_env_max = float(np.max(seg_mmd))
        # nº de picos MMD en los últimos 300 ms
        half_300 = int(round(300.0 * fs / 1000.0))
        last_300_start = max(0, sample_idx - half_300)
        mmd_num_peaks_last_300ms = int(np.sum((peaks_mmd >= last_300_start) & (peaks_mmd <= sample_idx)))
    else:
        dist_ms_mmd = None

    # --- D) DMACsLite ---
    dmac_fires = 0
    dmac_env_max = None
    if peaks_dmac is not None and len(peaks_dmac) > 0:
        _, dist_ms_dmac = closest_peak_distance(sample_idx, peaks_dmac, fs)
        if dist_ms_dmac is not None and abs(dist_ms_dmac) <= 40.0:
            dmac_fires = 1

        start_dmac, end_dmac = window_indices(sample_idx, 40.0, fs, len(env_dmac))
        seg_dmac = env_dmac[start_dmac:end_dmac]
        if seg_dmac.size > 0:
            dmac_env_max = float(np.max(seg_dmac))
    else:
        dist_ms_dmac = None

    # --- E) Clásicos ---
    def bool_fire_and_dist(peaks_arr):
        if peaks_arr is None or len(peaks_arr) == 0:
            return 0, None
        _, d_ms = closest_peak_distance(sample_idx, peaks_arr, fs)
        if d_ms is not None and abs(d_ms) <= 40.0:
            return 1, d_ms
        else:
            return 0, d_ms

    nk_fire, nk_dist_ms = bool_fire_and_dist(peaks_neurokit)
    gb_fire, gb_dist_ms = bool_fire_and_dist(peaks_gilbert)
    ch_fire, ch_dist_ms = bool_fire_and_dist(peaks_christov)

    num_classic_votes = nk_fire + gb_fire + ch_fire

    # --- F) SQI ---
    sqi_feats = get_sqi_features(sample_idx, sqi_array, fs)

    # --- G) Label (verdad) ---
    label_is_beat = 0
    if ann_beats is not None and len(ann_beats) > 0:
        tol_samples = int(round(label_tolerance_ms * fs / 1000.0))
        mask = (ann_beats >= sample_idx - tol_samples) & (ann_beats <= sample_idx + tol_samples)
        if np.any(mask):
            label_is_beat = 1

    # --- H) Montar todo en un dict plano ---
    row = {
        "record_id": record_id,
        "sample_idx": sample_idx,
        "time_sec": sample_idx / fs,

        # RR
        "rr_prev_ms": rr_feats["rr_prev_ms"],
        "rr_next_ms": rr_feats["rr_next_ms"],
        "rr_ratio": rr_feats["rr_ratio"],
        "instant_hr_bpm": rr_feats["instant_hr_bpm"],

        # QRS / morfología
        "qrs_energy_pm40": qrs_feats["qrs_energy_pm40"],
        "qrs_abs_sum_pm40": qrs_feats["qrs_abs_sum_pm40"],
        "qrs_max_amp": qrs_feats["qrs_max_amp"],
        "qrs_min_amp": qrs_feats["qrs_min_amp"],
        "qrs_peak_to_peak": qrs_feats["qrs_peak_to_peak"],
        "qrs_slope_max": qrs_feats["qrs_slope_max"],
        "qrs_width_est_ms": qrs_feats["qrs_width_est_ms"],

        # MMDLite
        "mmd_fires": mmd_fires,
        "mmd_dist_ms": dist_ms_mmd,
        "mmd_env_max_pm40": mmd_env_max,
        "mmd_num_peaks_last_300ms": mmd_num_peaks_last_300ms,

        # DMACsLite
        "dmac_fires": dmac_fires,
        "dmac_dist_ms": dist_ms_dmac,
        "dmac_env_max_pm40": dmac_env_max,

        # Clásicos
        "neurokit_fires": nk_fire,
        "neurokit_dist_ms": nk_dist_ms,
        "gilbert_fires": gb_fire,
        "gilbert_dist_ms": gb_dist_ms,
        "christov_fires": ch_fire,
        "christov_dist_ms": ch_dist_ms,
        "num_classic_votes": num_classic_votes,

        # SQI
        "sqi_local_pm250": sqi_feats["sqi_local_pm250"],
        "sqi_local_good": sqi_feats["sqi_local_good"],

        # etiqueta
        "label_is_beat": label_is_beat
    }

    return row


def build_features_for_record(
    record_id: str,
    fs: float,
    signal: np.ndarray,
    ann_beats: np.ndarray,
    candidate_indices: np.ndarray,
    peaks_mmd: np.ndarray,
    env_mmd: np.ndarray,
    peaks_dmac: np.ndarray,
    env_dmac: np.ndarray,
    peaks_neurokit: np.ndarray,
    peaks_gilbert: np.ndarray,
    peaks_christov: np.ndarray,
    sqi_array: np.ndarray
) -> pd.DataFrame:
    """
    Construye un DataFrame con una fila por candidato en candidate_indices.
    """
    rows = []
    for idx in candidate_indices:
        row = build_feature_row(
            record_id=record_id,
            sample_idx=int(idx),
            fs=fs,
            signal=signal,
            ann_beats=ann_beats,
            peaks_mmd=peaks_mmd,
            env_mmd=env_mmd,
            peaks_dmac=peaks_dmac,
            env_dmac=env_dmac,
            peaks_neurokit=peaks_neurokit,
            peaks_gilbert=peaks_gilbert,
            peaks_christov=peaks_christov,
            sqi_array=sqi_array,
        )
        rows.append(row)
    return pd.DataFrame(rows)