# mmd_aamt_lite.py
#
# Detector tipo:
#   MMD + AAMT + SSFPE (Max-Min Difference + Advanced Adaptive Multi-Threshold
#   + Estadística de filtrado de falsos positivos)
#
# Objetivo:
#   - Ser muy agresivo contra falsos positivos.
#   - Mantener buena Se aceptable, pero priorizar +P alto.
#
# API pública:
#   detect_r_peaks_mmdlite(ecg: np.ndarray, fs: float) -> np.ndarray
#   run_mmdlite(ecg: np.ndarray, fs: float) -> (peaks_mmd, env_mmd)
#
# Notas:
#   - Pensado para fs ≈ 360 Hz, pero debería funcionar en [200, 500] Hz.

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy import signal


# ---------------------------------------------------------------------
# 1) DSP BÁSICO COMÚN
# ---------------------------------------------------------------------
def _bandpass_ecg(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    Filtro pasabanda sencillo para realzar QRS: ~[5, 15] Hz.
    """
    ecg = np.asarray(ecg, dtype=float)
    nyq = fs / 2.0
    low = 5.0 / nyq
    high = 15.0 / nyq
    b, a = signal.butter(3, [low, high], btype="band")
    return signal.filtfilt(b, a, ecg)


def _normalize(ecg: np.ndarray) -> np.ndarray:
    m = float(np.mean(ecg))
    s = float(np.std(ecg) + 1e-8)
    return (ecg - m) / s


def _preprocess(ecg: np.ndarray, fs: float) -> np.ndarray:
    x = _bandpass_ecg(ecg, fs)
    x = signal.detrend(x)
    x = _normalize(x)
    return x


# ---------------------------------------------------------------------
# 2) MMD: Max-Min Difference "rápido"
# ---------------------------------------------------------------------
def _mmd_envelope(x: np.ndarray, fs: float) -> np.ndarray:
    """
    Calcula una envolvente MMD simple:
      MMD[n] = max(x[n-w:n+w]) - min(x[n-w:n+w])
    con ventana ~ 120 ms.

    Versión lite aproximada con envolvente de energía.
    """
    n = len(x)
    win_sec = 0.12
    half_win = max(1, int((win_sec * fs) / 2))

    padded = np.pad(x, (half_win, half_win), mode="edge")
    kernel = np.ones(2 * half_win + 1)

    abs_x = np.abs(x)
    env = signal.convolve(abs_x, kernel / kernel.size, mode="same")
    return env


# ---------------------------------------------------------------------
# 3) AAMT: Umbral adaptativo multi-nivel
# ---------------------------------------------------------------------
def _adaptive_threshold_aamt(env: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula un umbral adaptativo de estilo Pan-Tompkins pero con:
      - Nivel de señal (SPKI)
      - Nivel de ruido (NPKI)
      - Dos niveles: principal y de búsqueda

    Devuelve:
      thr_main: umbral instantáneo (detección normal)
      thr_search: umbral más bajo (búsqueda retrospectiva)
    """
    n = len(env)
    thr_main = np.zeros(n, dtype=float)
    thr_search = np.zeros(n, dtype=float)

    # Inicialización con percentiles
    init = env[: min(n, int(2.0 * fs))]
    spki = np.percentile(init, 90)
    npki = np.percentile(init, 50)

    alpha = 0.125  # factor de actualización

    for i in range(n):
        v = env[i]
        # Clasificación provisional señal / ruido
        if v > (npki + 0.25 * (spki - npki)):
            spki = (1 - alpha) * spki + alpha * v
        else:
            npki = (1 - alpha) * npki + alpha * v

        # Umbrales
        t_main = npki + 0.20 * (spki - npki)
        t_search = npki + 0.10 * (spki - npki)

        thr_main[i] = t_main
        thr_search[i] = t_search

    return thr_main, thr_search


# ---------------------------------------------------------------------
# 4) Detección de candidatos (con búsqueda retrospectiva simple)
# ---------------------------------------------------------------------
def _detect_candidates_mmd_aamt(env: np.ndarray, fs: float) -> np.ndarray:
    """
    1) Detecta picos por encima del umbral principal.
    2) Si hay pausa excesiva, usa el umbral de búsqueda
       para recuperar posibles latidos perdidos.
    """
    n = len(env)
    thr_main, thr_search = _adaptive_threshold_aamt(env, fs)

    # 1) Picos primarios
    distance = int(0.25 * fs)  # mínimo 250 ms entre picos
    peaks_main, _ = signal.find_peaks(env, height=thr_main, distance=distance)

    # 2) Búsqueda retrospectiva si hay RR muy largos
    if len(peaks_main) < 2:
        return peaks_main

    rr = np.diff(peaks_main)
    med_rr = np.median(rr)

    extra_peaks: List[int] = []
    for i in range(len(peaks_main) - 1):
        if rr[i] > 1.5 * med_rr:
            a = peaks_main[i]
            b = peaks_main[i + 1]
            seg = env[a:b]
            seg_thr = thr_search[a:b]
            local_peaks, props = signal.find_peaks(seg, height=seg_thr, distance=distance)
            for lp in local_peaks:
                idx_g = a + int(lp)
                extra_peaks.append(idx_g)

    if len(extra_peaks) == 0:
        return peaks_main

    all_peaks = np.unique(np.concatenate([peaks_main, np.array(extra_peaks, dtype=int)]))
    return all_peaks


# ---------------------------------------------------------------------
# 5) Refinamiento de pico a QRS real y SSFPE (limpieza estadística)
# ---------------------------------------------------------------------
def _refine_to_qrs(ecg: np.ndarray, peaks_env: np.ndarray, fs: float) -> np.ndarray:
    """
    Ajusta cada pico de la envolvente al máximo local
    de la señal filtrada en +/- 80 ms.
    """
    n = len(ecg)
    win = int(0.08 * fs)
    refined: List[int] = []
    for p in peaks_env:
        a = max(0, p - win)
        b = min(n, p + win)
        seg = ecg[a:b]
        if seg.size == 0:
            continue
        loc = int(np.argmax(np.abs(seg)))
        refined.append(a + loc)
    return np.array(refined, dtype=int)


def _ssfpe_filter(ecg: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    """
    SSFPE sencillo:
      - Filtra por RR extremadamente corto (doble pico).
      - Filtra por amplitud muy baja respecto a mediana local.
    """
    if peaks.size == 0:
        return peaks

    peaks = np.sort(peaks)
    rr = np.diff(peaks)
    if rr.size == 0:
        return peaks

    med_rr = np.median(rr)
    rr_min = 0.25 * med_rr
    rr_max = 2.5 * med_rr  # de momento solo se marca, no se usa agresivo

    keep = np.ones_like(peaks, dtype=bool)

    # 1) Filtro RR (doble detección)
    for i in range(1, len(peaks)):
        ri = peaks[i] - peaks[i - 1]
        if ri < rr_min:
            amp_curr = abs(ecg[peaks[i]]) if 0 <= peaks[i] < len(ecg) else 0
            amp_prev = abs(ecg[peaks[i - 1]]) if 0 <= peaks[i - 1] < len(ecg) else 0
            if amp_curr < amp_prev:
                keep[i] = False
            else:
                keep[i - 1] = False
        elif ri > rr_max:
            # aquí podríamos marcar para análisis futuro si hace falta
            pass

    peaks_rr = peaks[keep]
    if peaks_rr.size < 3:
        return peaks_rr

    # 2) Filtro de amplitud respecto a mediana
    amps = np.array([abs(ecg[p]) if 0 <= p < len(ecg) else 0 for p in peaks_rr])
    med_amp = np.median(amps)
    mask_amp = amps >= 0.2 * med_amp  # umbral muy conservador

    return peaks_rr[mask_amp]


def _final_clean(peaks: np.ndarray, fs: float) -> np.ndarray:
    """
    Última limpieza por período refractario mínimo (~180 ms).
    """
    if peaks.size == 0:
        return peaks

    peaks = np.sort(peaks)
    min_rr = int(0.18 * fs)
    clean: List[int] = []
    for p in peaks:
        if not clean or (p - clean[-1]) > min_rr:
            clean.append(p)
    return np.array(clean, dtype=int)


# ---------------------------------------------------------------------
# 6) Wrapper para Erpintos: run_mmdlite(signal, fs)
# ---------------------------------------------------------------------
def run_mmdlite(ecg: np.ndarray, fs: float):
    """
    Versión 'Erpintos-friendly':
      - Devuelve (peaks_mmd, env_mmd)
      - Usa el pipeline completo:
        preprocess -> MMD envelope -> AAMT -> refine -> SSFPE -> final_clean
    """
    if ecg is None or len(ecg) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    # 1) Preprocesado
    x = _preprocess(ecg, fs)

    # 2) Envolvente MMD
    env = _mmd_envelope(x, fs)

    # 3) Detección en envolvente
    cand_env = _detect_candidates_mmd_aamt(env, fs)

    # 4) Refinar a QRS reales
    cand_qrs = _refine_to_qrs(x, cand_env, fs)

    # 5) Limpieza estadística + refractario
    cand_clean = _ssfpe_filter(x, cand_qrs, fs)
    final_peaks = _final_clean(cand_clean, fs)

    return final_peaks, env


# ---------------------------------------------------------------------
# 7) API pública clásica: detect_r_peaks_mmdlite
# ---------------------------------------------------------------------
def detect_r_peaks_mmdlite(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    API clásica: solo devuelve los picos R limpios.
    Internamente reutiliza run_mmdlite.
    """
    peaks, _ = run_mmdlite(ecg, fs)
    return peaks