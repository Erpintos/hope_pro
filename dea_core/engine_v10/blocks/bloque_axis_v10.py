import numpy as np
from scipy.signal import find_peaks
from typing import Optional, Dict, Any, Tuple, List


# ============================================================
# AXIS / MORPHOLOGY V10 (single-lead)
#   - STABLE (monomórfico)
#   - ALTERNANS (alternancia de amplitud)
#   - POLYMORPHIC (cambios fuertes de forma)
#   - UNDETERMINED
# ============================================================

def _detect_r_peaks_quick(w: np.ndarray, fs: int) -> np.ndarray:
    """Detector rápido (no clínico) para alinear snippets."""
    w = np.asarray(w, dtype=float)
    if w.size < int(2 * fs):
        return np.array([], dtype=int)

    w_detr = w - np.median(w)
    abs_w = np.abs(w_detr)

    height_th = np.percentile(abs_w, 85)
    min_dist = int(0.25 * fs)  # 250 ms (hasta 240 lpm aprox)

    peaks, _ = find_peaks(abs_w, height=height_th, distance=min_dist)
    return np.asarray(peaks, dtype=int)


def _extract_qrs_snippets(
    ecg_window: np.ndarray,
    fs: int,
    r_peaks: Optional[np.ndarray] = None,
    win_ms: int = 200,
) -> Dict[str, Any]:
    """
    Extrae snippets alrededor de R para comparar morfología.
    Devuelve raw y norm (para correlaciones).
    """
    w = np.asarray(ecg_window, dtype=float)
    if w.size < int(2 * fs):
        return {"ok": False, "snippets_raw": None, "snippets_norm": None, "r_peaks": np.array([], dtype=int)}

    if r_peaks is None or len(r_peaks) < 3:
        r_peaks = _detect_r_peaks_quick(w, fs)

    if r_peaks is None or len(r_peaks) < 3:
        return {"ok": False, "snippets_raw": None, "snippets_norm": None, "r_peaks": np.array([], dtype=int)}

    half = int((win_ms / 1000.0) * fs / 2.0)
    raw_list = []
    norm_list = []
    good_peaks = []

    for p in r_peaks:
        start = p - half
        end = p + half
        if start < 0 or end > w.size:
            continue

        seg = w[start:end].astype(float)
        if seg.size < 10:
            continue

        # raw
        raw_list.append(seg.copy())
        good_peaks.append(int(p))

        # norm (robusta)
        seg_c = seg - np.median(seg)
        scale = np.max(np.abs(seg_c)) + 1e-9
        norm_list.append(seg_c / scale)

    if len(raw_list) < 3:
        return {"ok": False, "snippets_raw": None, "snippets_norm": None, "r_peaks": np.asarray(good_peaks, dtype=int)}

    return {
        "ok": True,
        "snippets_raw": np.stack(raw_list, axis=0),
        "snippets_norm": np.stack(norm_list, axis=0),
        "r_peaks": np.asarray(good_peaks, dtype=int),
    }


def _pairwise_corr_mean(snippets_norm: np.ndarray) -> Tuple[float, np.ndarray]:
    """Correlación latido-a-latido (cosine sim)."""
    n = snippets_norm.shape[0]
    corrs = []
    for i in range(n - 1):
        a = snippets_norm[i]
        b = snippets_norm[i + 1]
        num = float(np.sum(a * b))
        den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-9)
        corrs.append(num / den)
    if len(corrs) == 0:
        corrs = [0.0]
    corrs = np.asarray(corrs, dtype=float)
    return float(np.clip(np.nanmean(corrs), -1.0, 1.0)), corrs


def _amplitude_series(snippets_raw: np.ndarray) -> Tuple[np.ndarray, float]:
    """Serie de amplitud pico-a-pico + CV."""
    amps = []
    for seg in snippets_raw:
        mx = float(np.max(seg))
        mn = float(np.min(seg))
        amps.append(mx - mn)
    amps = np.asarray(amps, dtype=float)
    m = float(np.mean(amps)) if float(np.mean(amps)) > 0 else 1e-9
    cv = float(np.std(amps) / m)
    return amps, cv


def _alternans_corr(amps: np.ndarray) -> float:
    """Correlación con patrón alternante (+1,-1,+1,-1...)."""
    n = amps.size
    if n < 4:
        return 0.0
    alt = np.array([1 if i % 2 == 0 else -1 for i in range(n)], dtype=float)
    alt = (alt - np.mean(alt)) / (np.std(alt) + 1e-9)
    z = (amps - np.mean(amps)) / (np.std(amps) + 1e-9)
    return float(np.clip(np.corrcoef(z, alt)[0, 1], -1.0, 1.0))


def _polarity_switches(snippets_raw: np.ndarray) -> int:
    """
    “Polarity” aquí NO es eje clínico: es solo si el lóbulo dominante
    cambia de signo entre latidos (sirve como proxy de polimorfismo).
    """
    pol = []
    for seg in snippets_raw:
        mx = float(np.max(seg))
        mn = float(np.min(seg))
        pol.append(1 if abs(mx) >= abs(mn) else -1)
    pol = np.asarray(pol, dtype=int)
    if pol.size < 2:
        return 0
    return int(np.sum(pol[1:] != pol[:-1]))


def _classify_morphology(metrics: Dict[str, Any]) -> Dict[str, Any]:
    n_beats = int(metrics["n_beats"])
    if n_beats < 3:
        return {
            "pattern": "UNDETERMINED",
            "score_axis": 0,
            "confidence": 0.0,
            "interp": "Morfología insuficiente (pocos latidos).",
            "flags": ["AXIS_TOO_FEW_BEATS"],
        }

    stab = float(metrics["stability_index"])     # -1..1 (≈1 estable)
    amp_cv = float(metrics["amp_cv"])
    alt_c = float(metrics["alternans_corr"])
    pol_sw = int(metrics["polarity_switches"])

    flags: List[str] = []

    # Confianza base por nº latidos
    beats_score = min(1.0, n_beats / 8.0)

    # Heurísticas de patrón
    # STABLE: muy correlacionado + amplitud estable + sin flips
    if stab > 0.90 and amp_cv < 0.10 and pol_sw <= 1:
        pattern = "STABLE_AXIS"
        # conservador: no empuja shock
        score_axis = 0
        base_conf = 0.90
        interp = "Morfología QRS muy estable (monomórfica)."
        flags.append("AXIS_STABLE")

    # ALTERNANS: alternancia fuerte + CV moderada
    elif abs(alt_c) > 0.60 and 0.10 <= amp_cv <= 0.40 and pol_sw <= 2:
        pattern = "ALTERNANS"
        # apoyo leve, no decisivo
        score_axis = +1
        base_conf = 0.80
        interp = "Alternancia de amplitud QRS (alternans)."
        flags.append("AXIS_ALTERNANS")

    # POLYMORPHIC: baja correlación + CV alta o flips
    elif (stab < 0.45 and amp_cv >= 0.25) or (amp_cv >= 0.30 and pol_sw >= 2):
        pattern = "POLYMORPHIC"
        # apoyo moderado (pero no “forzar shock”)
        score_axis = +2
        base_conf = 0.85
        interp = "Morfología QRS polimórfica (compatible con TV polimórfica/Torsades)."
        flags.append("AXIS_POLYMORPHIC")

    else:
        pattern = "UNDETERMINED"
        score_axis = 0
        base_conf = 0.45
        interp = "Patrón morfológico no concluyente."
        flags.append("AXIS_UNDETERMINED")

    # Confianza final
    conf = float(np.clip(0.5 * base_conf + 0.5 * beats_score, 0.0, 1.0))

    # Recorte por baja confianza
    if conf < 0.50:
        score_axis = 0
        flags.append("AXIS_LOW_CONFIDENCE_ZEROED")

    return {
        "pattern": pattern,
        "score_axis": int(score_axis),
        "confidence": float(conf * 100.0),
        "interp": f"{interp} [confianza {conf*100:.0f}%]",
        "flags": flags,
    }


def bloque_axis_v10(
    ecg_window: np.ndarray,
    fs: int = 250,
    qrs_peaks: Optional[np.ndarray] = None,
    win_ms: int = 200,
    instability: Optional[float] = None,
    score_caos: Optional[float] = None,
) -> Dict[str, Any]:
    """
    BLOQUE AXIS (morfología) V10.
    Single-lead: detecta estabilidad/alternans/polimorfismo.

    - No calcula “eje” clínico.
    - No se usa en FV clara (gate por caos/instability).
    """
    # Gate por caos (no hacemos morfología en ritmo claramente fibrilatorio)
    if instability is not None and np.isfinite(instability) and instability >= 0.70:
        return {
            "axis_pattern": "UNDETERMINED",
            "score_axis": 0,
            "confidence": 0.0,
            "clinical_interpretation": "Se omite Axis: instability alta (sospecha de FV).",
            "axis_stability_index": 0.0,
            "amp_cv": 0.0,
            "alternans_corr": 0.0,
            "polarity_switches": 0,
            "n_beats": 0,
            "flags": ["AXIS_SKIPPED_HIGH_INSTABILITY"],
            "details": {"error": "SKIPPED_BY_INSTABILITY"},
        }

    if score_caos is not None and np.isfinite(score_caos) and score_caos >= 0.85:
        return {
            "axis_pattern": "UNDETERMINED",
            "score_axis": 0,
            "confidence": 0.0,
            "clinical_interpretation": "Se omite Axis: score_caos alto (ritmo fibrilatorio probable).",
            "axis_stability_index": 0.0,
            "amp_cv": 0.0,
            "alternans_corr": 0.0,
            "polarity_switches": 0,
            "n_beats": 0,
            "flags": ["AXIS_SKIPPED_HIGH_CHAOS"],
            "details": {"error": "SKIPPED_BY_CHAOS"},
        }

    w = np.asarray(ecg_window, dtype=float)
    if w.size < int(2 * fs):
        return {
            "axis_pattern": "UNDETERMINED",
            "score_axis": 0,
            "confidence": 0.0,
            "clinical_interpretation": "Ventana demasiado corta para Axis.",
            "axis_stability_index": 0.0,
            "amp_cv": 0.0,
            "alternans_corr": 0.0,
            "polarity_switches": 0,
            "n_beats": 0,
            "flags": ["AXIS_INSUFFICIENT_DATA"],
            "details": {"error": "INSUFFICIENT_DATA"},
        }

    # 1) Snippets
    sn = _extract_qrs_snippets(w, fs, r_peaks=qrs_peaks, win_ms=win_ms)
    if not sn.get("ok", False):
        return {
            "axis_pattern": "UNDETERMINED",
            "score_axis": 0,
            "confidence": 0.0,
            "clinical_interpretation": "No se han extraído QRS suficientes para Axis.",
            "axis_stability_index": 0.0,
            "amp_cv": 0.0,
            "alternans_corr": 0.0,
            "polarity_switches": 0,
            "n_beats": 0,
            "flags": ["AXIS_NO_QRS_SNIPPETS"],
            "details": {"error": "NO_QRS_SNIPPETS"},
        }

    snippets_raw = sn["snippets_raw"]
    snippets_norm = sn["snippets_norm"]

    # 2) Métricas
    stability_index, corrs = _pairwise_corr_mean(snippets_norm)
    amps, amp_cv = _amplitude_series(snippets_raw)
    alt_c = _alternans_corr(amps)
    pol_sw = _polarity_switches(snippets_raw)
    n_beats = int(snippets_raw.shape[0])

    metrics = {
        "stability_index": float(stability_index),
        "amp_cv": float(amp_cv),
        "alternans_corr": float(alt_c),
        "polarity_switches": int(pol_sw),
        "n_beats": int(n_beats),
        "corrs": corrs,
        "amps": amps,
    }

    # 3) Clasificación
    cls = _classify_morphology(metrics)

    return {
        "axis_pattern": cls["pattern"],
        "score_axis": int(cls["score_axis"]),
        "confidence": float(cls["confidence"]),  # 0–100
        "clinical_interpretation": cls["interp"],
        "axis_stability_index": float(stability_index),
        "amp_cv": float(amp_cv),
        "alternans_corr": float(alt_c),
        "polarity_switches": int(pol_sw),
        "n_beats": int(n_beats),
        "flags": cls.get("flags", []),
        "details": {
            "r_peaks": sn.get("r_peaks", np.array([], dtype=int)),
            "corrs": corrs,
            "amps": amps,
        },
    }