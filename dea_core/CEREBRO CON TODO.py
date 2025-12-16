"""
brain_rules_v10.py

Cerebro fisiológico del DEA:
- Evalúa métricas físicas (SQI, LPM, df_hz, spec_power, etc.)
- Aplica vetos duros (SQI muy bajo, RPM muy alto, etc.)
- Devuelve un cerebro_score (0-1) y banderas de decisión.
- Se fusiona luego con la IA (RF+CNN) con pesos 70/30 aprox.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple


# ============================
# DEBUG / ESTRUCTURAS
# ============================

@dataclass
class BrainDebug:
    """Info de depuración del cerebro en una ventana."""
    scores: Dict[str, float]
    veto_brain: bool
    permitir_shock: bool
    flags_rojas: List[str]
    bloques: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================
# 1. FUNCIONES DE PUNTAJE
# ==========================


def score_df_hz(df_hz: float) -> Tuple[float, List[str]]:
    """
    Frecuencia dominante en Hz (0.5–12 Hz aprox).

      Frec (Hz)     Ritmo típico                      Puntos SHOCK
      < 1.0         Bradicardia / asistolia             -3
      1.0–1.7       Ritmo sinusal normal                -2
      1.7–2.5       Taquicardia sinusal / SVT           -1
      2.5–3.5       Flutter / TV lenta                   0  (zona gris)
      3.5–5.0       TV rápida / VFL                     +2
      5.0–8.0       FV típica                           +3
      > 8.0         Ruido alta frecuencia               -3
    """
    flags: List[str] = []

    if df_hz is None or df_hz <= 0:
        return 0.0, ["DF_MISSING"]

    if df_hz < 1.0:
        flags.append("DF_BRADY_ASISTOLIA")
        return -3.0, flags

    if 1.0 <= df_hz < 1.7:
        flags.append("DF_SINUSAL_NORMAL")
        return -2.0, flags

    if 1.7 <= df_hz < 2.5:
        flags.append("DF_TAQ_SINUSAL_SVT")
        return -1.0, flags

    if 2.5 <= df_hz < 3.5:
        flags.append("DF_ZONA_GRIS_TV_LENTA")
        return 0.0, flags

    if 3.5 <= df_hz < 5.0:
        flags.append("DF_TV_RAPIDA_VFL")
        return +2.0, flags

    if 5.0 <= df_hz <= 8.0:
        flags.append("DF_FV_TIPICA")
        return +3.0, flags

    flags.append("DF_RUIDO_ALTA_FRECUENCIA")
    return -3.0, flags


 import numpy as np
from scipy.signal import welch



# ============================================
# 1. INSTABILITY PRINCIPAL: CV DE RR
# ============================================

def compute_rr_instability(ecg_window: np.ndarray, fs: int) -> float:
    """
    Inestabilidad basada en Coeficiente de Variación (CV) de intervalos R-R.
    Métrica principal para FV vs TV/NSR.
    """
    w = np.asarray(ecg_window, dtype=float)

    if w.size < fs or not np.isfinite(w).all():
        return np.nan

    # Umbral adaptativo simple
    min_height = np.percentile(np.abs(w), 75)

    # Evita contar doble latido por ruido (≥200 ms)
    peaks, _ = find_peaks(
        np.abs(w),
        height=min_height,
        distance=int(fs * 0.20)
    )

    # Necesitamos al menos 3 picos (2 RR)
    if len(peaks) < 3:
        return np.nan

    rr_intervals = np.diff(peaks)

    mean_rr = np.mean(rr_intervals)
    std_rr = np.std(rr_intervals)

    if mean_rr <= 0:
        return np.nan

    cv = std_rr / mean_rr
    return float(cv)


 
# ============================
# 2. CEREBRO GLOBAL (BLOQUES)
# ============================

def brain_score(metrics: Dict[str, float]) -> Tuple[float, bool, bool, BrainDebug]:
    """
    Calcula la nota global del cerebro (0–1 aprox) y vetos.

    metrics debe contener (cuando los tengas):
      sqi, lpm, df_hz, spec_power, amp_ptp, instability,
      sdnn, sampen, rpm

    Devuelve:
      cerebro_score (0–1),
      veto_brain (bool),
      permitir_shock (bool),
      debug (BrainDebug)
    """
    sqi = metrics.get("sqi", None)
    lpm = metrics.get("lpm", None)
    df_hz = metrics.get("df_hz", None)
    spec_power = metrics.get("spec_power", None)
    amp_ptp = metrics.get("amp_ptp", None)
    instability = metrics.get("instability", None)
    sdnn = metrics.get("sdnn", None)
    sampen = metrics.get("sampen", None)
    rpm = metrics.get("rpm", None)

    scores: Dict[str, float] = {}
    flags_rojas: List[str] = []
    veto_brain = False
    permitir_shock = True

    # ---- SQI ----
    s_sqi, veto_sqi, perm_sqi, flags_sqi = score_sqi(sqi)
    scores["sqi"] = s_sqi
    flags_rojas.extend(flags_sqi)
    if veto_sqi:
        veto_brain = True
    if not perm_sqi:
        permitir_shock = False

    # ---- RPM ----
    s_rpm, veto_rpm, flags_rpm = score_rpm(rpm)
    scores["rpm"] = s_rpm
    flags_rojas.extend(flags_rpm)
    if veto_rpm:
        veto_brain = True
        permitir_shock = False

    # ---- LPM ----
    s_lpm, flags_lpm = score_lpm(lpm)
    scores["lpm"] = s_lpm
    flags_rojas.extend(flags_lpm)

    # ---- df_hz ----
    s_df, flags_df = score_df_hz(df_hz)
    scores["df_hz"] = s_df
    flags_rojas.extend(flags_df)

    # ---- spec_power ----
    s_spec, flags_spec = score_spec_power(spec_power)
    scores["spec_power"] = s_spec
    flags_rojas.extend(flags_spec)

    # ---- amp_ptp ----
    s_amp, flags_amp, veto_amp = score_amp_ptp(amp_ptp)
    scores["amp_ptp"] = s_amp
    flags_rojas.extend(flags_amp)
    if veto_amp:
        veto_brain = True
        permitir_shock = False

    # ---- instability ----
    s_inst, flags_inst = score_instability(instability)
    scores["instability"] = s_inst
    flags_rojas.extend(flags_inst)

    # ---- sdnn ----
    s_sdnn, flags_sdnn = score_sdnn(sdnn)
    scores["sdnn"] = s_sdnn
    flags_rojas.extend(flags_sdnn)

    # ---- sampen ----
    s_samp, flags_samp = score_sampen(sampen)
    scores["sampen"] = s_samp
    flags_rojas.extend(flags_samp)

    # ---- coherencia LPM-Hz ----
    s_coh, flags_coh = score_coherencia_lpm_hz(lpm, df_hz, sqi)
    scores["coherencia_lpm_hz"] = s_coh
    flags_rojas.extend(flags_coh)

    # ======================
    # BLOQUES (muy simple)
    # ======================

    # Bloque señal: SQI + RPM
    bloque_senal = s_sqi + s_rpm

    # Bloque ritmo: LPM + df_hz
    bloque_ritmo = s_lpm + s_df

    # Bloque energía: spec_power + amp_ptp
    bloque_energia = s_spec + s_amp

    # Bloque caos: instability + sampen
    bloque_caos = s_inst + s_samp

    # Bloque variabilidad: sdnn
    bloque_variab = s_sdnn

    bloques = {
        "senal": bloque_senal,
        "ritmo": bloque_ritmo,
        "energia": bloque_energia,
        "caos": bloque_caos,
        "variabilidad": bloque_variab,
    }

    # Score bruto: suma de todos los scores
    score_bruto = sum(scores.values())

    # Normalización muy simple a [0, 1] (para empezar):
    # supondremos rango [-20, +20] aprox → mapeamos linealmente
    cerebro_score = (score_bruto + 20.0) / 40.0
    cerebro_score = max(0.0, min(1.0, cerebro_score))

    debug = BrainDebug(
        scores=scores,
        veto_brain=veto_brain,
        permitir_shock=permitir_shock,
        flags_rojas=flags_rojas,
        bloques=bloques,
    )

    return cerebro_score, veto_brain, permitir_shock, debug


# ======================================================
# SDNN: REGULARIDAD TEMPORAL (COMPLEMENTO A INSTABILITY)
# ======================================================

def _get_rr_intervals_ms_from_signal(ecg_window, fs):
    """
    Extrae intervalos RR en ms a partir de la ventana ECG.
    Versión simple V10, consistente con lo que ya usamos para RR/instability.
    """
    w = np.asarray(ecg_window, dtype=float)

    if w.size < fs or not np.isfinite(w).all():
        return np.array([])

    # Umbral dinámico sencillo sobre la envolvente
    abs_w = np.abs(w)
    min_height = np.percentile(abs_w, 75)  # parte alta de la señal

    # Distancia mínima 200 ms (nadie late >300 lpm)
    min_dist = int(fs * 0.20)

    peaks, _ = find_peaks(
        abs_w,
        height=min_height,
        distance=min_dist
    )

    if len(peaks) < 2:
        return np.array([])

    # Diferencias en muestras → ms
    rr_samples = np.diff(peaks)
    rr_ms = (rr_samples / fs) * 1000.0
    return rr_ms


def compute_sdnn_ms(ecg_window, fs=250):
    """
    SDNN en milisegundos (desviación estándar de intervalos RR).
    Si no hay datos suficientes → NaN.
    """
    rr_ms = _get_rr_intervals_ms_from_signal(ecg_window, fs)
    if rr_ms.size < 2:
        return np.nan

    sdnn = np.std(rr_ms, ddof=1)  # muestral
    return float(sdnn)


def score_sdnn(sdnn_ms):
    """
    Puntaje suave de regularidad por SDNN (ms).

    - SDNN muy bajo  → ritmo metronómico (NSR rígido / TV monomórfica)
    - SDNN muy alto  → temporalmente caótico (FA/FV/ruido)

    OJO: aquí NO decidimos shock, solo organizamos el ritmo.
    Pesos pequeños a propósito.
    """
    if not np.isfinite(sdnn_ms) or sdnn_ms <= 0:
        return 0

    # < 20 ms: súper metronómico
    if sdnn_ms < 20.0:
        return -1   # “muy organizado”

    # 20–60 ms: regular / algo rígido → neutro
    if sdnn_ms < 60.0:
        return 0

    # 60–150 ms: variabilidad fisiológica normal → neutro
    if sdnn_ms < 150.0:
        return 0

    # >150 ms: muy irregular en tiempo → refuerzo suave de caos
    return +1


# ======================================================
# BLOQUE CAOS V10 (INSTABILITY + SDNN)
# ======================================================

def bloque_caos(ecg_window, fs=250):
    """
    BLOQUE_CAOS V10:
      - instability (tu métrica principal de caos morfológico)
      - sdnn_ms (regularidad temporal de RR)
      - combinación ligera de ambos

    Devuelve solo lo que necesita el cerebro.
    """
    # 1) Inestabilidad morfológica (ya la tienes implementada)
    instability_val = compute_instability(ecg_window, fs)
    score_inst = score_instability(instability_val)

    # 2) Regularidad temporal (SDNN)
    sdnn_ms = compute_sdnn_ms(ecg_window, fs)
    score_sd = score_sdnn(sdnn_ms)

    # 3) Score total del bloque CAOS (peso fuerte = instability, SDNN = modulador)
    score_caos = score_inst + score_sd

    return {
        "instability": float(instability_val),
        "score_instability": int(score_inst),
        "sdnn_ms": float(sdnn_ms) if np.isfinite(sdnn_ms) else np.nan,
        "score_sdnn": int(score_sd),
        "score_caos": int(score_caos),
    }

    import numpy as np
from scipy.signal import find_peaks, welch

# ============================================================
# 1) INSTABILITY PRINCIPAL (0-10)  –  "CAOS MORFOLÓGICO"
# ============================================================

def compute_instability(ecg_window: np.ndarray, fs: int = 250) -> float:
    """
    Instabilidad 0-10 combinando:
      - variabilidad de amplitud entre 'latidos'
      - variabilidad espectral entre segmentos
    
    0-2  -> muy estable (sinusal, TV monomórfica)
    2-4  -> estable
    4-6  -> inestable (TV polimórfica / torsades)
    6-8  -> muy inestable (FV organizada)
    8-10 -> caos extremo (FV caótica / artefacto salvaje)
    """
    w = np.asarray(ecg_window, dtype=float)
    if w.size < fs * 2:
        return 0.0

    # Normalizar (centrar + escalar)
    w_norm = w - np.median(w)
    std = np.std(w_norm)
    if std > 0:
        w_norm = w_norm / std

    # Detectar picos aproximados (no hace falta QRS perfecto)
    peaks, _ = find_peaks(
        np.abs(w_norm),
        distance=int(0.20 * fs),  # ≥200 ms
        height=0.5                # umbral fijo sencillo
    )

    # Si casi no hay picos, usamos solo variabilidad espectral
    if len(peaks) < 3:
        inst_spec = _instability_spectral_only(w_norm, fs)
        return float(np.clip(inst_spec * 10.0, 0.0, 10.0))

    # 1) variabilidad de amplitud entre "latidos"
    inst_amp = _instability_amplitude(w_norm, peaks)

    # 2) variabilidad espectral entre segmentos
    inst_spec = _instability_spectral(w_norm, fs)

    # 3) combinar (espectral pesa algo más para FV)
    inst = 0.4 * inst_amp + 0.6 * inst_spec

    return float(np.clip(inst * 10.0, 0.0, 10.0))


def _instability_amplitude(signal: np.ndarray, peaks: np.ndarray) -> float:
    """Coeficiente de variación de la amplitud pico-a-pico entre latidos."""
    if len(peaks) < 3:
        return 0.5  # valor intermedio

    amps = []
    for i in range(len(peaks) - 1):
        seg = signal[peaks[i]:peaks[i+1]]
        if seg.size > 0:
            amps.append(seg.max() - seg.min())

    if len(amps) < 2 or np.mean(amps) <= 0:
        return 0.0

    cv = np.std(amps) / np.mean(amps)
    return float(min(1.0, cv))


def _instability_spectral(signal: np.ndarray, fs: int) -> float:
    """Variabilidad espectral entre segmentos (0-1)."""
    seg_len = int(0.5 * fs)  # 0.5 s
    if signal.size < 2 * seg_len:
        return 0.0

    dom_freqs = []

    for i in range(0, signal.size - seg_len, seg_len // 2):
        seg = signal[i:i+seg_len]
        f, Pxx = welch(seg, fs=fs, nperseg=min(256, seg.size))
        mask = (f >= 2.0) & (f <= 20.0)
        if np.any(mask) and Pxx[mask].sum() > 0:
            f_dom = f[mask][np.argmax(Pxx[mask])]
            dom_freqs.append(f_dom)

    if len(dom_freqs) < 2:
        return 0.0

    mean_f = np.mean(dom_freqs)
    if mean_f <= 0:
        return 0.0

    std_f = np.std(dom_freqs)
    inst = std_f / mean_f  # 0 = súper estable, >1 muy variable

    return float(min(1.0, inst * 2.0))  # normalizamos un poco


def _instability_spectral_only(signal: np.ndarray, fs: int) -> float:
    """Fallback cuando no hay picos claros."""
    if signal.size < fs:
        return 0.0

    f, Pxx = welch(signal, fs=fs, nperseg=min(512, signal.size))
    mask = (f >= 2.0) & (f <= 20.0)
    if not np.any(mask) or Pxx[mask].sum() == 0:
        return 0.0

    f_band = f[mask]
    P_band = Pxx[mask]

    mean_f = np.sum(f_band * P_band) / np.sum(P_band)
    var_f = np.sum(((f_band - mean_f) ** 2) * P_band) / np.sum(P_band)
    bw = np.sqrt(max(0.0, var_f))  # ancho de banda

    # NSR/TV: 1-3 Hz, FV organizada: 4-6 Hz, FV caótica: >6 Hz
    return float(min(1.0, bw / 6.0))


def score_instability(instability_val: float) -> int:
    """
    Mapea instability 0-10 a score de caos (-2 .. +3).
    """
    if not np.isfinite(instability_val):
        return 0

    v = float(instability_val)

    if v < 2.0:
        return -2  # muy estable → empuja a NO_SHOCK
    elif v < 4.0:
        return -1  # estable
    elif v < 6.0:
        return +1  # inestable
    elif v < 8.0:
        return +2  # muy inestable
    else:
        return +3  # caos extremo


# ============================================================
# 2) SDNN (RR EN ms) ROBUSTO  +  SCORE CON CONTEXTO
# ============================================================

def _get_rr_intervals_ms_robust(ecg_window: np.ndarray,
                                fs: int,
                                min_peaks: int = 6) -> np.ndarray:
    """
    Extrae RR en ms con:
      - picos por altura + prominencia
      - filtrado de RR fisiológicos (200-1500 ms)
    """
    w = np.asarray(ecg_window, dtype=float)
    if w.size < fs * 2:
        return np.array([])

    abs_w = np.abs(w)
    p75 = np.percentile(abs_w, 75)
    min_height = p75
    min_dist = int(fs * 0.20)  # ≥200 ms

    peaks, props = find_peaks(
        abs_w,
        height=min_height,
        distance=min_dist,
        prominence=min_height * 0.5
    )

    # filtrar por prominencia relativa
    if "prominences" in props and peaks.size > 3:
        prom = props["prominences"]
        med_prom = np.median(prom)
        good = peaks[prom > med_prom * 0.3]
        if good.size >= 3:
            peaks = good

    if peaks.size < min_peaks:
        return np.array([])

    rr_samples = np.diff(peaks)
    rr_ms = (rr_samples / fs) * 1000.0

    # RR fisiológicos 200-1500 ms (40-300 lpm)
    mask = (rr_ms >= 200.0) & (rr_ms <= 1500.0)
    rr_valid = rr_ms[mask]

    if rr_valid.size < (min_peaks - 1):
        return np.array([])

    return rr_valid


def compute_sdnn_ms(ecg_window: np.ndarray, fs: int = 250) -> float:
    """
    SDNN en milisegundos (ms).
    Devuelve NaN si no hay RR fiables suficientes.
    """
    rr_ms = _get_rr_intervals_ms_robust(ecg_window, fs)
    if rr_ms.size < 2:
        return float("nan")

    sdnn = np.std(rr_ms, ddof=1)
    return float(sdnn)


def score_sdnn(sdnn_ms: float, instability_val: float | None = None) -> int:
    """
    Score de regularidad basado en SDNN (ms),
    con ajuste de seguridad usando instability.
    """
    if not np.isfinite(sdnn_ms) or sdnn_ms <= 0:
        return 0

    s = float(sdnn_ms)
    inst = float(instability_val) if instability_val is not None else None

    # Caso especial: mucha "instability" pero SDNN muy bajo
    # → suena a TV monomórfica rápida más que a FV caótica.
    if inst is not None and inst > 6.0 and s < 20.0:
        return -2  # penaliza: no tratamos esto como caos FV

    # Umbrales base
    # <20 ms → metronómico (TV muy estable / marcapasos / NSR muy rígido)
    if s < 20.0:
        return -1
    # 20-60 ms → regular (NSR estresado, TV no tan rígida)
    if s < 60.0:
        return 0
    # 60-150 ms → variabilidad fisiológica (NSR normal)
    if s < 150.0:
        return 0
    # >150 ms → muy irregular (FA/FV inicial)
    return +1


# ============================================================
# 3) BLOQUE_CAOS V10 – LO QUE USA EL CEREBRO
# ============================================================

def _interpretar_caos_combinado(instability_val: float,
                                sdnn_ms: float) -> str:
    """Solo para logs/debug (no afecta a la decisión)."""
    # texto SDNN
    if not np.isfinite(sdnn_ms):
        sd = "SDNN no disponible"
    elif sdnn_ms < 20:
        sd = "RR metronómicos"
    elif sdnn_ms < 60:
        sd = "RR rígidos"
    elif sdnn_ms < 150:
        sd = "RR normales"
    else:
        sd = "RR muy irregulares"

    # texto instability
    v = instability_val
    if v < 2.0:
        inst = "MORFOLOGÍA muy estable"
    elif v < 4.0:
        inst = "MORFOLOGÍA estable"
    elif v < 6.0:
        inst = "MORFOLOGÍA inestable"
    elif v < 8.0:
        inst = "MORFOLOGÍA muy inestable"
    else:
        inst = "MORFOLOGÍA caótica"

    return f"{inst} | {sd}"


def bloque_caos(ecg_window: np.ndarray, fs: int = 250) -> dict:
    """
    BLOQUE_CAOS V10.

    Devuelve lo que necesita el cerebro:
      - instability         (0-10)
      - score_instability   (-2..+3)
      - sdnn_ms             (ms, puede ser NaN)
      - score_sdnn          (-1..+1)
      - score_caos          (-2..+3)  -> este es el que se suma en cerebro_score
    """
    # 1) métrica principal de caos
    instability_val = compute_instability(ecg_window, fs)
    score_inst = score_instability(instability_val)

    # 2) regularidad temporal (SDNN)
    sdnn_ms = compute_sdnn_ms(ecg_window, fs)
    score_sd = score_sdnn(sdnn_ms, instability_val)

    # 3) combinación (70% caos morfológico, 30% SDNN)
    score_caos = 0.7 * score_inst + 0.3 * score_sd
    # límites de seguridad:
    # si el caos global es muy bajo, no puede acabar sumando fuerte a shock
    if instability_val < 2.0:
        score_caos = min(score_caos, -1.0)

    score_caos = int(round(score_caos))

    return {
        "instability": float(instability_val),
        "score_instability": int(score_inst),
        "sdnn_ms": float(sdnn_ms) if np.isfinite(sdnn_ms) else float("nan"),
        "score_sdnn": int(score_sd),
        "score_caos": int(score_caos),
        "interpretacion_caos": _interpretar_caos_combinado(instability_val, sdnn_ms),
    }

    version optimizada 

    def _instability_spectral(signal: np.ndarray, fs: int) -> float:
    """
    Variabilidad espectral entre segmentos (0-1), optimizada:
      - Limita el nº de segmentos
      - Adapta nperseg
      - Evita Welch en segmentos demasiado cortos
    """
    seg_len = int(0.5 * fs)  # 0.5 s
    if signal.size < 2 * seg_len:
        return 0.0

    # nº máximo de segmentos que vamos a mirar
    n_segments = min(8, signal.size // seg_len)
    if n_segments <= 0:
        return 0.0

    step = max(1, (signal.size - seg_len) // n_segments)

    dom_freqs: list[float] = []

    for i in range(0, signal.size - seg_len, step):
        seg = signal[i:i+seg_len]
        if seg.size < seg_len // 2:
            continue

        # Welch con nperseg adaptativo
        nperseg = min(256, seg.size // 2)
        if nperseg < 32:   # demasiado corto → no fiable
            continue

        f, Pxx = welch(seg, fs=fs, nperseg=nperseg)
        mask = (f >= 2.0) & (f <= 20.0)

        if np.any(mask) and Pxx[mask].sum() > 0:
            f_dom = f[mask][np.argmax(Pxx[mask])]
            dom_freqs.append(float(f_dom))

    if len(dom_freqs) < 2:
        return 0.0

    dom_freqs = np.asarray(dom_freqs, dtype=float)
    mean_f = np.mean(dom_freqs)
    if mean_f <= 0:
        return 0.0

    std_f = np.std(dom_freqs)
    inst = std_f / mean_f  # 0 estable, >1 muy variable

    return float(min(1.0, inst * 2.0))

    ajuste pequeñño en compute sdnn
    def compute_sdnn_ms(ecg_window: np.ndarray, fs: int = 250) -> float:
    """
    SDNN en milisegundos (ms).
    Devuelve np.nan si no hay RR fiables suficientes.
    """
    rr_ms = _get_rr_intervals_ms_robust(ecg_window, fs)
    if rr_ms.size < 2:
        return np.nan

    sdnn = np.std(rr_ms, ddof=1)
    return float(sdnn)
    
    timeout

    def compute_sdnn_ms_safe(ecg_window: np.ndarray,
                         fs: int = 250,
                         max_time_ms: int = 20) -> float:
    """
    Igual que compute_sdnn_ms, pero aborta si tarda más de max_time_ms.
    Útil para lazo en tiempo real.
    """
    import time

    t0 = time.time()
    sdnn = compute_sdnn_ms(ecg_window, fs)
    elapsed_ms = (time.time() - t0) * 1000.0

    if elapsed_ms > max_time_ms:
        # Aquí en producción podrías loggear un warning
        return np.nan

    return sdnn

    este sustituye al bloque anterior de ritmo añadimos velocimetro

    import numpy as np



# ============================================================
# 3. CEREBRO V10: FUSIÓN DE BLOQUES
# ============================================================
# Suponemos que YA tienes implementados:
#   - bloque_velocimetro_v10(ecg_window, fs_ecg)
#   - bloque_caos_v10_final(ecg_window, fs_ecg)
#   - bloque_qrs_width(ecg_window, fs_ecg)
#   - bloque_axis(ecg_window, fs_ecg)
# Ajusta nombres si cambian en tu repo.


def cerebro_v10(ecg_window: np.ndarray,
                fs_ecg: int = 250,
                resp_window: np.ndarray | None = None,
                fs_resp: int | None = None) -> dict:
    """
    CEREBRO V10: decisión SHOCK / NO_SHOCK integrando:
      - FC (velocímetro)
      - CAOS (instability + SampEn + SDNN)
      - RESPIRACIÓN (impedancia / EDR)
      - QRS width
      - Axis
    """

    # 1. Bloques individuales
    caos = bloque_caos_v10_final(ecg_window, fs_ecg)
    vel = bloque_velocimetro_v10(ecg_window, fs_ecg)
    resp = bloque_respiracion_v10(
        ecg_window=ecg_window,
        fs_ecg=fs_ecg,
        score_caos=caos["score_caos"],
        resp_window=resp_window,
        fs_resp=fs_resp,
    )
    qrs = bloque_qrs_width(ecg_window, fs_ecg)
    axis = bloque_axis(ecg_window, fs_ecg)

    # 2. Aplicar veto duro por respiración (solo impedancia, no EDR)
    veto_resp = (
        resp["source"] == "impedance"
        and resp["score_resp_rate"] <= -2
        and resp["resp_confidence"] >= 0.6
    )

    # 3. Fusionar scores si no hay veto
    scores = {
        "fc": vel.get("score_rate", 0),             # p.e. -3 a +2
        "respiration": resp.get("score_resp_rate", 0),  # 0 o negativo si respiración
        "caos": caos.get("score_caos", 0),          # -3 a +3
        "qrs_width": qrs.get("score_width", 0),     # -2 a +3
        "axis": axis.get("score_axis", 0),          # -2 a +3
    }

    weights = {
        "fc": 0.15,
        "respiration": 0.25,   # respiración tiene peso alto SOLO si existe
        "caos": 0.25,
        "qrs_width": 0.20,
        "axis": 0.15,
    }

    # Si no tenemos respiración útil, poner peso 0 a respiración
    if resp["source"] in ("none", "edr"):
        weights["respiration"] = 0.0

    score_final = 0.0
    total_w = 0.0
    for k, s in scores.items():
        w = weights.get(k, 0.0)
        score_final += s * w
        total_w += w
    if total_w > 0:
        score_final /= total_w

    # 4. Decisión final
    if veto_resp:
        final_decision = "NO_SHOCK"
        primary_reason = "RESPIRACION_PRESENTE_IMPEDANCIA"
    else:
        if score_final >= 2.0:
            final_decision = "SHOCK_ADVISED"
            primary_reason = "SCORE_ALTO_RITMO_SHOCKABLE"
        elif score_final >= 0.5:
            final_decision = "SHOCK_CONSIDER"
            primary_reason = "SCORE_INTERMEDIO"
        else:
            final_decision = "NO_SHOCK"
            primary_reason = "SCORE_BAJO"

    return {
        "final_decision": final_decision,
        "final_score": float(score_final),
        "primary_reason": primary_reason,
        "blocks": {
            "caos": caos,
            "velocimetro": vel,
            "respiracion": resp,
            "qrs_width": qrs,
            "axis": axis,
        },
    }

    import numpy as np
from scipy.signal import find_peaks

def compute_resp_rpm(resp_window: np.ndarray,
                     fs: int = 50,
                     max_rpm: float = 40.0
                     ) -> tuple[float, float, int, list[str]]:
    """
    Calcula respiraciones por minuto (RPM) a partir de señal de impedancia / respiración.

    Devuelve:
      - rpm: respiraciones por minuto
      - confidence: 0.0–1.0
      - n_cycles: nº de ciclos respiratorios válidos detectados
      - flags: lista de flags cualitativos (p.ej. POSSIBLE_AGONAL_BREATHING)
    """
    w = np.asarray(resp_window, dtype=float)

    if w.size < fs * 5 or not np.isfinite(w).all():
        return 0.0, 0.0, 0, []

    # Quitar media
    w = w - np.mean(w)

    # Detectar picos (máximos) de respiración
    # Se asume rango 4–40 rpm → periodos 1.5–15 s
    min_dist_sec = 1.0   # no permitimos respiraciones más rápidas de 60 rpm
    min_dist = int(min_dist_sec * fs)

    peaks, _ = find_peaks(w, distance=min_dist)

    if peaks.size < 2:
        return 0.0, 0.0, int(peaks.size), []

    # Intervalos entre picos en segundos
    intervals = np.diff(peaks) / fs

    # Filtrar intervalos fisiológicos
    # 4–40 rpm → periodos 1.5–15 s
    valid_mask = (intervals >= 1.5) & (intervals <= 15.0)
    valid_int = intervals[valid_mask]

    if valid_int.size < 2:
        return 0.0, 0.0, int(valid_int.size), []

    mean_T = float(np.mean(valid_int))
    if mean_T <= 0:
        return 0.0, 0.0, int(valid_int.size), []

    rpm = 60.0 / mean_T

    # Confianza: baja variabilidad = más confiable
    std_T = float(np.std(valid_int, ddof=1))
    cv_T = std_T / mean_T if mean_T > 0 else 1.0
    confidence = float(np.clip(1.0 - cv_T, 0.0, 1.0))

    # Clamp fisiológico
    if not np.isfinite(rpm) or rpm <= 0:
        rpm = 0.0
        confidence = 0.0
    else:
        rpm = float(np.clip(rpm, 2.0, max_rpm))

    # --- Flags adicionales ---
    flags: list[str] = []

    # Detección simple de patrón agónico:
    # respiración muy lenta pero presente + buena confianza
    if 4.0 <= rpm < 8.0 and confidence > 0.5:
        flags.append("POSSIBLE_AGONAL_BREATHING")

    return rpm, confidence, int(valid_int.size), flags
def score_resp_rate(rpm: float, confidence: float) -> int:
    """
    Score respiratorio simple para cerebro:
      0  = normal
      1  = leve alteración
      2  = grave
      3  = muy grave / riesgo vital
    """
    if confidence < 0.4 or rpm <= 0:
        return 0

    if rpm < 8.0:
        return 3     # apnea / agónica grave
    if rpm < 12.0:
        return 2     # bradipnea
    if rpm <= 20.0:
        return 0     # normal
    if rpm <= 30.0:
        return 1     # taquipnea
    return 2         # hiperventilación severa


def bloque_respiracion(resp_window: np.ndarray,
                       fs: int = 50) -> dict:
    """
    Bloque RESPIRACIÓN usando canal de impedancia / respiración.
    """
    rpm, conf, n_cycles, extra_flags = compute_resp_rpm(resp_window, fs)
    score = score_resp_rate(rpm, conf)

    if rpm == 0.0 or conf < 0.4 or n_cycles < 2:
        main_flag = "NO_RESP_SIGNAL"
    elif rpm < 8.0:
        main_flag = "BRADIPNEA"
    elif rpm <= 20.0:
        main_flag = "RESP_NORMAL"
    elif rpm <= 30.0:
        main_flag = "TAQUIPNEA"
    else:
        main_flag = "RESP_ALTA"

    resp_flags = [main_flag]
    for f in extra_flags:
        if f not in resp_flags:
            resp_flags.append(f)

    return {
        "resp_rpm": float(rpm),
        "resp_confidence": float(conf),
        "resp_n_cycles": int(n_cycles),
        "score_resp_rate": int(score),
        "resp_flags": resp_flags,
        "source": "impedance",
    }
from scipy.signal import find_peaks, welch
from scipy.interpolate import interp1d

def compute_rpm_edr(ecg_window: np.ndarray, fs: int = 250) -> float:
    """
    RPM derivadas de ECG (EDR) por modulación de amplitud de R.
    Si no es fiable, devuelve 0.0
    """
    w = np.asarray(ecg_window, dtype=float)

    if w.size < fs * 5 or not np.isfinite(w).all():
        return 0.0

    # Detectar picos R (simplificado, asumiendo QRS visibles)
    min_height = np.percentile(np.abs(w), 75)
    distance = int(fs * 0.25)  # ≥250 ms

    peaks, props = find_peaks(w, height=min_height, distance=distance)

    if peaks.size < 4:
        return 0.0

    peak_times = peaks / fs
    peak_amps = props["peak_heights"]

    fs_resample = 4.0
    t_new = np.arange(peak_times[0], peak_times[-1], 1.0 / fs_resample)
    if t_new.size < 10:
        return 0.0

    f_interp = interp1d(peak_times, peak_amps, kind="linear", fill_value="extrapolate")
    edr = f_interp(t_new)
    edr = edr - np.mean(edr)

    freqs, power = welch(edr, fs=fs_resample, nperseg=min(edr.size, 256))

    mask = (freqs >= 0.1) & (freqs <= 0.75)  # ~6–45 rpm
    if not np.any(mask) or np.sum(power[mask]) == 0:
        return 0.0

    f_band = freqs[mask]
    p_band = power[mask]
    idx = np.argmax(p_band)
    resp_hz = f_band[idx]

    rpm = float(resp_hz * 60.0)
    if rpm <= 0 or not np.isfinite(rpm):
        return 0.0

    # Clamp razonable para EDR
    return float(np.clip(rpm, 4.0, 30.0))
def bloque_respiracion_v10(ecg_window: np.ndarray,
                           fs_ecg: int,
                           score_caos: float,
                           instability: float | None = None,
                           resp_window: np.ndarray | None = None,
                           fs_resp: int | None = None) -> dict:
    """
    Wrapper de respiración para el cerebro V10.

    Prioridad:
      1) Canal de impedancia (si disponible)
      2) EDR por ECG (solo si ritmo NO caótico y baja inestabilidad)
    """
    # 1. Si tenemos canal respiratorio dedicado → usarlo como gold standard
    if resp_window is not None and fs_resp is not None:
        return bloque_respiracion(resp_window, fs_resp)

    # 2. Sin canal respiración: EDR solo si el ritmo no es caótico
    if score_caos < 0 and ecg_window is not None and fs_ecg is not None:
        # Si la inestabilidad es alta, ni siquiera nos fiamos de EDR
        if instability is not None and instability > 4.0:
            return {
                "resp_rpm": 0.0,
                "resp_confidence": 0.0,
                "resp_n_cycles": 0,
                "score_resp_rate": 0,
                "resp_flags": ["EDR_UNRELIABLE_DUE_CHAOS"],
                "source": "none",
            }

        rpm_edr = compute_rpm_edr(ecg_window, fs_ecg)

        # Umbrales de confianza más estrictos
        if 8.0 <= rpm_edr <= 24.0:
            conf = 0.6
        elif 6.0 <= rpm_edr <= 30.0:
            conf = 0.4
        elif rpm_edr > 0:
            conf = 0.1
        else:
            conf = 0.0

        return {
            "resp_rpm": float(rpm_edr),
            "resp_confidence": float(conf),
            "resp_n_cycles": -1,
            "score_resp_rate": 0,  # EDR no hace veto duro
            "resp_flags": ["EDR_ONLY"] if rpm_edr > 0 else ["EDR_NO_RPM"],
            "source": "edr",
        }

    # 3. Si el ritmo es caótico o no se puede medir respiración, devolvemos neutro
    return {
        "resp_rpm": 0.0,
        "resp_confidence": 0.0,
        "resp_n_cycles": 0,
        "score_resp_rate": 0,
        "resp_flags": ["NO_RESP_ESTIMATE"],
        "source": "none",
    }
caos = bloque_caos_v10_final(ecg_window, fs_ecg)

resp = bloque_respiracion_v10(
    ecg_window=ecg_window,
    fs_ecg=fs_ecg,
    score_caos=caos["score_caos"],
    instability=caos.get("instability"),
    resp_window=resp_window,   # si lo tienes
    fs_resp=fs_resp,           # si lo tienes
)

ahora nuevas implementaciones
def analyze_agonal_pattern(rpm: float,
                           confidence: float) -> str:
    """
    Clasifica patrón respiratorio a nivel alto.

    Categorías:
      - NO_RESP            → No hay dato fiable
      - NORMAL_BREATHING   → 8–20 rpm
      - TACHYPNEA          → >20 rpm
      - SEVERE_BRADYPNEA   → 6–8 rpm
      - POSSIBLE_AGONAL    → 4–6 rpm
      - APNEA_OR_NO_BREATH → <4 rpm (>0 o 0)
    """
    if confidence < 0.4 or rpm <= 0:
        return "NO_RESP"

    if rpm >= 20.0:
        return "TACHYPNEA"

    if rpm >= 8.0:
        return "NORMAL_BREATHING"

    # Aquí ya rpm < 8
    if rpm < 4.0:
        return "APNEA_OR_NO_BREATH"

    if rpm < 6.0:
        return "POSSIBLE_AGONAL_BREATHING"

    return "SEVERE_BRADYPNEA"
def bloque_respiracion(resp_window: np.ndarray,
                       fs: int = 50) -> dict:
    """
    Bloque RESPIRACIÓN usando canal de impedancia / respiración.
    """
    rpm, conf, n_cycles, extra_flags = compute_resp_rpm(resp_window, fs)
    score = score_resp_rate(rpm, conf)

    # Flag principal simple
    if rpm == 0.0 or conf < 0.4 or n_cycles < 2:
        main_flag = "NO_RESP_SIGNAL"
    elif rpm < 8.0:
        main_flag = "BRADYPNEA"
    elif rpm <= 20.0:
        main_flag = "RESP_NORMAL"
    elif rpm <= 30.0:
        main_flag = "TAQUIPNEA"
    else:
        main_flag = "RESP_ALTA"

    resp_flags = [main_flag]
    for f in extra_flags:
        if f not in resp_flags:
            resp_flags.append(f)

    # NUEVO: patrón de alto nivel (incluye agónica)
    resp_pattern = analyze_agonal_pattern(rpm, conf)
    if resp_pattern == "POSSIBLE_AGONAL_BREATHING" \
       and "POSSIBLE_AGONAL_BREATHING" not in resp_flags:
        resp_flags.append("POSSIBLE_AGONAL_BREATHING")

    return {
        "resp_rpm": float(rpm),
        "resp_confidence": float(conf),
        "resp_n_cycles": int(n_cycles),
        "score_resp_rate": int(score),
        "resp_flags": resp_flags,
        "resp_pattern": resp_pattern,   # ← NUEVO
        "source": "impedance",
    }
def bloque_respiracion_v10(ecg_window: np.ndarray,
                           fs_ecg: int,
                           score_caos: float,
                           instability: float | None = None,
                           resp_window: np.ndarray | None = None,
                           fs_resp: int | None = None) -> dict:
    """
    Wrapper de respiración para el cerebro V10.

    Prioridad:
      1) Canal de impedancia (si disponible)
      2) EDR por ECG (solo si ritmo NO caótico y baja inestabilidad)
    """
    # 1. Si tenemos canal respiratorio dedicado → usarlo como referencia
    if resp_window is not None and fs_resp is not None and resp_window.size > 0:
        return bloque_respiracion(resp_window, fs_resp)

    # 2. Sin canal respiración: EDR solo si el ritmo no es caótico
    if score_caos < 0 and ecg_window is not None and fs_ecg is not None:
        # Veto por inestabilidad: mucho caos → EDR basura
        if instability is not None and instability > 4.0:
            return {
                "resp_rpm": 0.0,
                "resp_confidence": 0.0,
                "resp_n_cycles": 0,
                "score_resp_rate": 0,
                "resp_flags": ["EDR_UNRELIABLE_DUE_CHAOS"],
                "resp_pattern": "NO_RESP",
                "source": "none",
            }

        rpm_edr = compute_rpm_edr(ecg_window, fs_ecg)

        # Umbrales de confianza estrictos para EDR
        if 8.0 <= rpm_edr <= 24.0:
            conf = 0.6
        elif 6.0 <= rpm_edr <= 30.0 and rpm_edr > 0:
            conf = 0.4
        elif rpm_edr > 0:
            conf = 0.1
        else:
            conf = 0.0

        resp_pattern = analyze_agonal_pattern(rpm_edr, conf) if conf > 0 else "NO_RESP"

        flags = []
        if rpm_edr > 0:
            flags.append("EDR_ONLY")
        else:
            flags.append("EDR_NO_RPM")

        # No usamos EDR para veto duro, solo contexto suave
        return {
            "resp_rpm": float(rpm_edr),
            "resp_confidence": float(conf),
            "resp_n_cycles": -1,
            "score_resp_rate": 0,
            "resp_flags": flags,
            "resp_pattern": resp_pattern,
            "source": "edr",
        }

    # 3. Si el ritmo es caótico o no se puede medir respiración, devolvemos neutro
    return {
        "resp_rpm": 0.0,
        "resp_confidence": 0.0,
        "resp_n_cycles": 0,
        "score_resp_rate": 0,
        "resp_flags": ["NO_RESP_ESTIMATE"],
        "resp_pattern": "NO_RESP",
        "source": "none",
    }
def detect_pre_arrest_scenario(hr_bpm: float,
                               hr_confidence: float | None,
                               resp_rpm: float,
                               resp_conf: float,
                               resp_pattern: str,
                               score_caos: float,
                               instability: float) -> dict:
    """
    Detecta el escenario 'se nos apaga delante':
      - Bradicardia
      - Respiración agónica o muy lenta
      - Caos aún no masivo (pre-FV)
    """
    scenario = {
        "scenario_detected": False,
        "scenario_type": "NONE",
        "recommend_cpr": False,
        "reason": "",
    }

    if hr_confidence is not None and hr_confidence < 40:
        return scenario

    # Condición base: datos respiratorios decentes
    if resp_conf < 0.5 or resp_pattern == "NO_RESP":
        return scenario

    # Bradicardia + respiración agónica / bradipnea severa
    brady = 30.0 <= hr_bpm <= 60.0
    very_brady = hr_bpm < 40.0

    agonal_like = resp_pattern == "POSSIBLE_AGONAL_BREATHING"
    severe_brady_resp = resp_pattern == "SEVERE_BRADYPNEA"
    apnea_like = resp_pattern == "APNEA_OR_NO_BREATH"

    # Caos subclínico: no FV franca todavía
    pre_caos = -1.0 <= score_caos <= 2.0 and instability >= 3.0

    if (brady and (agonal_like or severe_brady_resp or apnea_like) and pre_caos):
        scenario["scenario_detected"] = True
        scenario["scenario_type"] = "PRE_ARREST_BRADY_AGONAL"
        scenario["recommend_cpr"] = True

        msg = (
            f"HR={hr_bpm:.0f} bpm, "
            f"RR={resp_rpm:.1f} rpm ({resp_pattern}), "
            f"instability={instability:.1f}, score_caos={score_caos:.1f}"
        )
        scenario["reason"] = msg

    return scenario
def apply_resp_agonal_override(base_decision: str,
                               pre_arrest_scenario: dict) -> str:
    """
    Ajuste final de decisión:
      - Si hay escenario PRE_ARREST_BRADY_AGONAL → NO_SHOCK_RCP
      - En cualquier otro caso → se mantiene la decisión base.
    """
    if not pre_arrest_scenario.get("scenario_detected", False):
        return base_decision

    if pre_arrest_scenario.get("scenario_type") == "PRE_ARREST_BRADY_AGONAL":
        # Aquí el mensaje clave NO es 'no shock', es 'RCP YA'.
        return "NO_SHOCK_RCP_ADVISED"

    return base_decision
vel = bloque_frecuencia(ecg_window, fs_ecg)          # ya lo tienes
caos = bloque_caos_v10_final(ecg_window, fs_ecg)     # ya lo tienes
resp = bloque_respiracion_v10(ecg_window, fs_ecg,
                              score_caos=caos["score_caos"],
                              instability=caos.get("instability"),
                              resp_window=resp_window,
                              fs_resp=fs_resp)

# 1) Decisión base (lo que ya hacías con scores)
base_decision = decision_v10_base(vel, caos, resp, qrs, axis)

# 2) Detectar escenario pre-paro
pre_arrest = detect_pre_arrest_scenario(
    hr_bpm=vel["bpm"],
    hr_confidence=None,  # si no tienes, pon None
    resp_rpm=resp["resp_rpm"],
    resp_conf=resp["resp_confidence"],
    resp_pattern=resp["resp_pattern"],
    score_caos=caos["score_caos"],
    instability=caos["instability"],
)

# 3) Ajustar decisión final
final_decision = apply_resp_agonal_override(base_decision, pre_arrest)

añadir

def compute_rpm_edr_mejorado(ecg_window: np.ndarray, fs: int = 250) -> tuple[float, float]:
    """
    Versión que también calcula confianza basada en regularidad RR.
    """
    rpm = compute_rpm_edr(ecg_window, fs)
    
    w = np.asarray(ecg_window, dtype=float)
    if w.size < fs * 3:
        return rpm, 0.0
    
    min_height = np.percentile(np.abs(w), 75)
    peaks, _ = find_peaks(w, height=min_height, distance=int(fs * 0.25))
    
    if len(peaks) >= 4:
        rr = np.diff(peaks) / fs
        if np.mean(rr) > 0:
            cv = np.std(rr) / np.mean(rr)
            cv = min(cv, 1.0)
            rr_confidence = max(0.0, 1.0 - cv)
        else:
            rr_confidence = 0.3
    else:
        rr_confidence = 0.3
    
    return float(rpm), float(rr_confidence)

    cambiar 
    rpm_edr = compute_rpm_edr(ecg_window, fs_ecg)

if 8.0 <= rpm_edr <= 24.0:
    conf = 0.6
elif 6.0 <= rpm_edr <= 30.0 and rpm_edr > 0:
    conf = 0.4
elif rpm_edr > 0:
    conf = 0.1
else:
    conf = 0.0

    por rpm_edr, rr_conf = compute_rpm_edr_mejorado(ecg_window, fs_ecg)

# Conf fisiológica por rango (como ya tenías)
if 8.0 <= rpm_edr <= 24.0:
    phys_conf = 0.6
elif 6.0 <= rpm_edr <= 30.0 and rpm_edr > 0:
    phys_conf = 0.4
elif rpm_edr > 0:
    phys_conf = 0.1
else:
    phys_conf = 0.0

# Confianza final combinando fisiología + regularidad RR
conf = phys_conf * rr_conf


algo asi tambien 

import numpy as np
from scipy.signal import find_peaks

def compute_resp_rpm(resp_window: np.ndarray,
                     fs: int = 50,
                     max_rpm: float = 40.0
                     ) -> tuple[float, float, int, list[str]]:
    """
    Calcula respiraciones por minuto (RPM) a partir de señal de impedancia / respiración.

    Devuelve:
      - rpm: respiraciones por minuto
      - confidence: 0.0–1.0
      - n_cycles: nº de ciclos respiratorios válidos detectados
      - flags: lista de flags cualitativos (p.ej. POSSIBLE_AGONAL_BREATHING)
    """
    w = np.asarray(resp_window, dtype=float)

    if w.size < fs * 5 or not np.isfinite(w).all():
        return 0.0, 0.0, 0, []

    # Quitar media
    w = w - np.mean(w)

    # Detectar picos (máximos) de respiración
    # Se asume rango 4–40 rpm → periodos 1.5–15 s
    min_dist_sec = 1.0   # no permitimos respiraciones más rápidas de 60 rpm
    min_dist = int(min_dist_sec * fs)

    peaks, _ = find_peaks(w, distance=min_dist)

    if peaks.size < 2:
        return 0.0, 0.0, int(peaks.size), []

    # Intervalos entre picos en segundos
    intervals = np.diff(peaks) / fs

    # Filtrar intervalos fisiológicos
    # 4–40 rpm → periodos 1.5–15 s
    valid_mask = (intervals >= 1.5) & (intervals <= 15.0)
    valid_int = intervals[valid_mask]

    if valid_int.size < 2:
        return 0.0, 0.0, int(valid_int.size), []

    mean_T = float(np.mean(valid_int))
    if mean_T <= 0:
        return 0.0, 0.0, int(valid_int.size), []

    rpm = 60.0 / mean_T

    # Confianza: baja variabilidad = más confiable
    std_T = float(np.std(valid_int, ddof=1))
    cv_T = std_T / mean_T if mean_T > 0 else 1.0
    confidence = float(np.clip(1.0 - cv_T, 0.0, 1.0))

    # Clamp fisiológico
    if not np.isfinite(rpm) or rpm <= 0:
        rpm = 0.0
        confidence = 0.0
    else:
        rpm = float(np.clip(rpm, 2.0, max_rpm))

    # --- Flags adicionales ---
    flags: list[str] = []

    # Detección simple de patrón agónico:
    # respiración muy lenta pero presente + buena confianza
    if 4.0 <= rpm < 8.0 and confidence > 0.5:
        flags.append("POSSIBLE_AGONAL_BREATHING")

    return rpm, confidence, int(valid_int.size), flags
def score_resp_rate(rpm: float, confidence: float) -> int:
    """
    Score respiratorio simple para cerebro:
      0  = normal
      1  = leve alteración
      2  = grave
      3  = muy grave / riesgo vital
    """
    if confidence < 0.4 or rpm <= 0:
        return 0

    if rpm < 8.0:
        return 3     # apnea / agónica grave
    if rpm < 12.0:
        return 2     # bradipnea
    if rpm <= 20.0:
        return 0     # normal
    if rpm <= 30.0:
        return 1     # taquipnea
    return 2         # hiperventilación severa


def bloque_respiracion(resp_window: np.ndarray,
                       fs: int = 50) -> dict:
    """
    Bloque RESPIRACIÓN usando canal de impedancia / respiración.
    """
    rpm, conf, n_cycles, extra_flags = compute_resp_rpm(resp_window, fs)
    score = score_resp_rate(rpm, conf)

    if rpm == 0.0 or conf < 0.4 or n_cycles < 2:
        main_flag = "NO_RESP_SIGNAL"
    elif rpm < 8.0:
        main_flag = "BRADIPNEA"
    elif rpm <= 20.0:
        main_flag = "RESP_NORMAL"
    elif rpm <= 30.0:
        main_flag = "TAQUIPNEA"
    else:
        main_flag = "RESP_ALTA"

    resp_flags = [main_flag]
    for f in extra_flags:
        if f not in resp_flags:
            resp_flags.append(f)

    return {
        "resp_rpm": float(rpm),
        "resp_confidence": float(conf),
        "resp_n_cycles": int(n_cycles),
        "score_resp_rate": int(score),
        "resp_flags": resp_flags,
        "source": "impedance",
    }
from scipy.signal import find_peaks, welch
from scipy.interpolate import interp1d

def compute_rpm_edr(ecg_window: np.ndarray, fs: int = 250) -> float:
    """
    RPM derivadas de ECG (EDR) por modulación de amplitud de R.
    Si no es fiable, devuelve 0.0
    """
    w = np.asarray(ecg_window, dtype=float)

    if w.size < fs * 5 or not np.isfinite(w).all():
        return 0.0

    # Detectar picos R (simplificado, asumiendo QRS visibles)
    min_height = np.percentile(np.abs(w), 75)
    distance = int(fs * 0.25)  # ≥250 ms

    peaks, props = find_peaks(w, height=min_height, distance=distance)

    if peaks.size < 4:
        return 0.0

    peak_times = peaks / fs
    peak_amps = props["peak_heights"]

    fs_resample = 4.0
    t_new = np.arange(peak_times[0], peak_times[-1], 1.0 / fs_resample)
    if t_new.size < 10:
        return 0.0

    f_interp = interp1d(peak_times, peak_amps, kind="linear", fill_value="extrapolate")
    edr = f_interp(t_new)
    edr = edr - np.mean(edr)

    freqs, power = welch(edr, fs=fs_resample, nperseg=min(edr.size, 256))

    mask = (freqs >= 0.1) & (freqs <= 0.75)  # ~6–45 rpm
    if not np.any(mask) or np.sum(power[mask]) == 0:
        return 0.0

    f_band = freqs[mask]
    p_band = power[mask]
    idx = np.argmax(p_band)
    resp_hz = f_band[idx]

    rpm = float(resp_hz * 60.0)
    if rpm <= 0 or not np.isfinite(rpm):
        return 0.0

    # Clamp razonable para EDR
    return float(np.clip(rpm, 4.0, 30.0))
def bloque_respiracion_v10(ecg_window: np.ndarray,
                           fs_ecg: int,
                           score_caos: float,
                           instability: float | None = None,
                           resp_window: np.ndarray | None = None,
                           fs_resp: int | None = None) -> dict:
    """
    Wrapper de respiración para el cerebro V10.

    Prioridad:
      1) Canal de impedancia (si disponible)
      2) EDR por ECG (solo si ritmo NO caótico y baja inestabilidad)
    """
    # 1. Si tenemos canal respiratorio dedicado → usarlo como gold standard
    if resp_window is not None and fs_resp is not None:
        return bloque_respiracion(resp_window, fs_resp)

    # 2. Sin canal respiración: EDR solo si el ritmo no es caótico
    if score_caos < 0 and ecg_window is not None and fs_ecg is not None:
        # Si la inestabilidad es alta, ni siquiera nos fiamos de EDR
        if instability is not None and instability > 4.0:
            return {
                "resp_rpm": 0.0,
                "resp_confidence": 0.0,
                "resp_n_cycles": 0,
                "score_resp_rate": 0,
                "resp_flags": ["EDR_UNRELIABLE_DUE_CHAOS"],
                "source": "none",
            }

        rpm_edr = compute_rpm_edr(ecg_window, fs_ecg)

        # Umbrales de confianza más estrictos
        if 8.0 <= rpm_edr <= 24.0:
            conf = 0.6
        elif 6.0 <= rpm_edr <= 30.0:
            conf = 0.4
        elif rpm_edr > 0:
            conf = 0.1
        else:
            conf = 0.0

        return {
            "resp_rpm": float(rpm_edr),
            "resp_confidence": float(conf),
            "resp_n_cycles": -1,
            "score_resp_rate": 0,  # EDR no hace veto duro
            "resp_flags": ["EDR_ONLY"] if rpm_edr > 0 else ["EDR_NO_RPM"],
            "source": "edr",
        }

    # 3. Si el ritmo es caótico o no se puede medir respiración, devolvemos neutro
    return {
        "resp_rpm": 0.0,
        "resp_confidence": 0.0,
        "resp_n_cycles": 0,
        "score_resp_rate": 0,
        "resp_flags": ["NO_RESP_ESTIMATE"],
        "source": "none",
    }
caos = bloque_caos_v10_final(ecg_window, fs_ecg)

resp = bloque_respiracion_v10(
    ecg_window=ecg_window,
    fs_ecg=fs_ecg,
    score_caos=caos["score_caos"],
    instability=caos.get("instability"),
    resp_window=resp_window,   # si lo tienes
    fs_resp=fs_resp,           # si lo tienes
)

ahora nuevas implementaciones
def analyze_agonal_pattern(rpm: float,
                           confidence: float) -> str:
    """
    Clasifica patrón respiratorio a nivel alto.

    Categorías:
      - NO_RESP            → No hay dato fiable
      - NORMAL_BREATHING   → 8–20 rpm
      - TACHYPNEA          → >20 rpm
      - SEVERE_BRADYPNEA   → 6–8 rpm
      - POSSIBLE_AGONAL    → 4–6 rpm
      - APNEA_OR_NO_BREATH → <4 rpm (>0 o 0)
    """
    if confidence < 0.4 or rpm <= 0:
        return "NO_RESP"

    if rpm >= 20.0:
        return "TACHYPNEA"

    if rpm >= 8.0:
        return "NORMAL_BREATHING"

    # Aquí ya rpm < 8
    if rpm < 4.0:
        return "APNEA_OR_NO_BREATH"

    if rpm < 6.0:
        return "POSSIBLE_AGONAL_BREATHING"

    return "SEVERE_BRADYPNEA"
def bloque_respiracion(resp_window: np.ndarray,
                       fs: int = 50) -> dict:
    """
    Bloque RESPIRACIÓN usando canal de impedancia / respiración.
    """
    rpm, conf, n_cycles, extra_flags = compute_resp_rpm(resp_window, fs)
    score = score_resp_rate(rpm, conf)

    # Flag principal simple
    if rpm == 0.0 or conf < 0.4 or n_cycles < 2:
        main_flag = "NO_RESP_SIGNAL"
    elif rpm < 8.0:
        main_flag = "BRADYPNEA"
    elif rpm <= 20.0:
        main_flag = "RESP_NORMAL"
    elif rpm <= 30.0:
        main_flag = "TAQUIPNEA"
    else:
        main_flag = "RESP_ALTA"

    resp_flags = [main_flag]
    for f in extra_flags:
        if f not in resp_flags:
            resp_flags.append(f)

    # NUEVO: patrón de alto nivel (incluye agónica)
    resp_pattern = analyze_agonal_pattern(rpm, conf)
    if resp_pattern == "POSSIBLE_AGONAL_BREATHING" \
       and "POSSIBLE_AGONAL_BREATHING" not in resp_flags:
        resp_flags.append("POSSIBLE_AGONAL_BREATHING")

    return {
        "resp_rpm": float(rpm),
        "resp_confidence": float(conf),
        "resp_n_cycles": int(n_cycles),
        "score_resp_rate": int(score),
        "resp_flags": resp_flags,
        "resp_pattern": resp_pattern,   # ← NUEVO
        "source": "impedance",
    }
def bloque_respiracion_v10(ecg_window: np.ndarray,
                           fs_ecg: int,
                           score_caos: float,
                           instability: float | None = None,
                           resp_window: np.ndarray | None = None,
                           fs_resp: int | None = None) -> dict:
    """
    Wrapper de respiración para el cerebro V10.

    Prioridad:
      1) Canal de impedancia (si disponible)
      2) EDR por ECG (solo si ritmo NO caótico y baja inestabilidad)
    """
    # 1. Si tenemos canal respiratorio dedicado → usarlo como referencia
    if resp_window is not None and fs_resp is not None and resp_window.size > 0:
        return bloque_respiracion(resp_window, fs_resp)

    # 2. Sin canal respiración: EDR solo si el ritmo no es caótico
    if score_caos < 0 and ecg_window is not None and fs_ecg is not None:
        # Veto por inestabilidad: mucho caos → EDR basura
        if instability is not None and instability > 4.0:
            return {
                "resp_rpm": 0.0,
                "resp_confidence": 0.0,
                "resp_n_cycles": 0,
                "score_resp_rate": 0,
                "resp_flags": ["EDR_UNRELIABLE_DUE_CHAOS"],
                "resp_pattern": "NO_RESP",
                "source": "none",
            }

        rpm_edr = compute_rpm_edr(ecg_window, fs_ecg)

        # Umbrales de confianza estrictos para EDR
        if 8.0 <= rpm_edr <= 24.0:
            conf = 0.6
        elif 6.0 <= rpm_edr <= 30.0 and rpm_edr > 0:
            conf = 0.4
        elif rpm_edr > 0:
            conf = 0.1
        else:
            conf = 0.0

        resp_pattern = analyze_agonal_pattern(rpm_edr, conf) if conf > 0 else "NO_RESP"

        flags = []
        if rpm_edr > 0:
            flags.append("EDR_ONLY")
        else:
            flags.append("EDR_NO_RPM")

        # No usamos EDR para veto duro, solo contexto suave
        return {
            "resp_rpm": float(rpm_edr),
            "resp_confidence": float(conf),
            "resp_n_cycles": -1,
            "score_resp_rate": 0,
            "resp_flags": flags,
            "resp_pattern": resp_pattern,
            "source": "edr",
        }

    # 3. Si el ritmo es caótico o no se puede medir respiración, devolvemos neutro
    return {
        "resp_rpm": 0.0,
        "resp_confidence": 0.0,
        "resp_n_cycles": 0,
        "score_resp_rate": 0,
        "resp_flags": ["NO_RESP_ESTIMATE"],
        "resp_pattern": "NO_RESP",
        "source": "none",
    }
def detect_pre_arrest_scenario(hr_bpm: float,
                               hr_confidence: float | None,
                               resp_rpm: float,
                               resp_conf: float,
                               resp_pattern: str,
                               score_caos: float,
                               instability: float) -> dict:
    """
    Detecta el escenario 'se nos apaga delante':
      - Bradicardia
      - Respiración agónica o muy lenta
      - Caos aún no masivo (pre-FV)
    """
    scenario = {
        "scenario_detected": False,
        "scenario_type": "NONE",
        "recommend_cpr": False,
        "reason": "",
    }

    if hr_confidence is not None and hr_confidence < 40:
        return scenario

    # Condición base: datos respiratorios decentes
    if resp_conf < 0.5 or resp_pattern == "NO_RESP":
        return scenario

    # Bradicardia + respiración agónica / bradipnea severa
    brady = 30.0 <= hr_bpm <= 60.0
    very_brady = hr_bpm < 40.0

    agonal_like = resp_pattern == "POSSIBLE_AGONAL_BREATHING"
    severe_brady_resp = resp_pattern == "SEVERE_BRADYPNEA"
    apnea_like = resp_pattern == "APNEA_OR_NO_BREATH"

    # Caos subclínico: no FV franca todavía
    pre_caos = -1.0 <= score_caos <= 2.0 and instability >= 3.0

    if (brady and (agonal_like or severe_brady_resp or apnea_like) and pre_caos):
        scenario["scenario_detected"] = True
        scenario["scenario_type"] = "PRE_ARREST_BRADY_AGONAL"
        scenario["recommend_cpr"] = True

        msg = (
            f"HR={hr_bpm:.0f} bpm, "
            f"RR={resp_rpm:.1f} rpm ({resp_pattern}), "
            f"instability={instability:.1f}, score_caos={score_caos:.1f}"
        )
        scenario["reason"] = msg

    return scenario
def apply_resp_agonal_override(base_decision: str,
                               pre_arrest_scenario: dict) -> str:
    """
    Ajuste final de decisión:
      - Si hay escenario PRE_ARREST_BRADY_AGONAL → NO_SHOCK_RCP
      - En cualquier otro caso → se mantiene la decisión base.
    """
    if not pre_arrest_scenario.get("scenario_detected", False):
        return base_decision

    if pre_arrest_scenario.get("scenario_type") == "PRE_ARREST_BRADY_AGONAL":
        # Aquí el mensaje clave NO es 'no shock', es 'RCP YA'.
        return "NO_SHOCK_RCP_ADVISED"

    return base_decision
vel = bloque_frecuencia(ecg_window, fs_ecg)          # ya lo tienes
caos = bloque_caos_v10_final(ecg_window, fs_ecg)     # ya lo tienes
resp = bloque_respiracion_v10(ecg_window, fs_ecg,
                              score_caos=caos["score_caos"],
                              instability=caos.get("instability"),
                              resp_window=resp_window,
                              fs_resp=fs_resp)

# 1) Decisión base (lo que ya hacías con scores)
base_decision = decision_v10_base(vel, caos, resp, qrs, axis)

# 2) Detectar escenario pre-paro
pre_arrest = detect_pre_arrest_scenario(
    hr_bpm=vel["bpm"],
    hr_confidence=None,  # si no tienes, pon None
    resp_rpm=resp["resp_rpm"],
    resp_conf=resp["resp_confidence"],
    resp_pattern=resp["resp_pattern"],
    score_caos=caos["score_caos"],
    instability=caos["instability"],
)

# 3) Ajustar decisión final
final_decision = apply_resp_agonal_override(base_decision, pre_arrest)

def apply_resp_agonal_override(base_decision: str,
                               pre_arrest_scenario: dict) -> str:
    """
    Solo corrige cuando la base ya dice NO_SHOCK/observación.
    Nunca quita un shock claro por solo respiración.
    """
    if not pre_arrest_scenario.get("scenario_detected", False):
        return base_decision

    # Si la base YA era shock → no tocamos
    if base_decision.startswith("SHOCK"):
        return base_decision

    if pre_arrest_scenario.get("recommend_cpr", False):
        return "NO_SHOCK_RCP_ADVISED"

    return base_decision

    