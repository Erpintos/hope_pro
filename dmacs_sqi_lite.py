# dmacs_sqi_lite.py
#
# Detector "Knowledge-Based":
#   SQI + dMACs (diccionario de filtros adaptativos)
#
# Este módulo da:
#
#   run_dmacslite(ecg, fs) -> (peaks_dmac, env_dmac)
#   detect_r_peaks_dmacslite(ecg, fs) -> picos R
#
# Filosofía:
#   • SQI analiza calidad de señal
#   • dMACs elige el filtro más adecuado según ruido
#   • Filtrado + envolvente + umbrales + limpieza
#
# Pensado para ser complemento perfecto del MMD:
#   – MMD: muy agresivo en FP (alta precisión)
#   – DMACs: robusto en ruido, buen recall en señales difíciles

from __future__ import annotations
import numpy as np
from scipy import signal
from typing import List, Tuple


# ============================================================
# 1) QUALITY INDEX (SQI)
# ============================================================
def _compute_sqi(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    SQI simple por ventana móvil:
    - Relación entre energía de banda QRS vs energía total.
    - Devuelve vector [0..1], por muestra.
    """
    ecg = np.asarray(ecg, float)
    n = len(ecg)

    # Filtro banda QRS (~5–20 Hz)
    b, a = signal.butter(3, [5/fs*2, 20/fs*2], btype='bandpass')
    qrs_band = signal.filtfilt(b, a, ecg)

    # Energía local (ventana 250 ms)
    win = int(0.25 * fs)
    if win < 5: win = 5
    kernel = np.ones(win)

    energy_full = signal.convolve(ecg**2, kernel, mode='same')
    energy_qrs = signal.convolve(qrs_band**2, kernel, mode='same')

    sqi = energy_qrs / (energy_full + 1e-8)

    # Normalización suave
    sqi = np.clip(sqi, 0, 1)
    return sqi


# ============================================================
# 2) dMACs: DICCIONARIO DE FILTROS
# ============================================================
def _filter_low_noise(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Filtro rápido (poco agresivo)."""
    b, a = signal.butter(1, [5/fs*2, 15/fs*2], btype='band')
    return signal.filtfilt(b, a, ecg)


def _filter_mid_noise(ecg, fs):
    """
    Filtro banda (5–40 Hz aprox) para zonas de calidad media.
    Si el segmento es demasiado corto para filtfilt, lo devolvemos tal cual.
    """
    ecg = np.asarray(ecg, dtype=float)

    # Filtro Butterworth
    low = 5.0 / (fs / 2.0)
    high = 40.0 / (fs / 2.0)
    b, a = signal.butter(3, [low, high], btype="band")

    # padlen que usa filtfilt por defecto:
    padlen = 3 * (max(len(a), len(b)) - 1)

    # Si el segmento es más corto que padlen, no filtramos
    if ecg.size <= padlen:
        return ecg

    return signal.filtfilt(b, a, ecg)


def _filter_high_noise(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    Filtro para zonas de alto ruido.
    Si el segmento es demasiado corto para filtfilt, lo devolvemos tal cual.
    """
    ecg = np.asarray(ecg, dtype=float)

    # Definición del filtro (usa lo que tú tuvieras aquí)
    nyq = fs / 2.0
    cutoff = 35.0 / nyq          # ej. pasa-bajo 35 Hz
    b, a = signal.butter(3, cutoff, btype="low")

    # ---- PARTE IMPORTANTE: evitar error de filtfilt ----
    padlen = 3 * (max(len(a), len(b)) - 1)
    if ecg.size <= padlen:
        # segmento demasiado corto -> no filtramos, devolvemos original
        return ecg

    return signal.filtfilt(b, a, ecg)


def _apply_dmacs(ecg: np.ndarray, sqi: np.ndarray, fs: float) -> np.ndarray:
    """
    Selecciona el filtro adecuado según la calidad local:
      - SQI > 0.8  => limpio
      - 0.5–0.8     => medio
      - <0.5       => ruidoso
    """
    n = len(ecg)
    out = np.zeros(n)

    # Procesado local mediante ventanas
    win = int(0.25 * fs)
    if win < 10: win = 10

    for i in range(0, n, win):
        j = min(i + win, n)
        seg = ecg[i:j]
        mean_sqi = float(np.mean(sqi[i:j]))

        if mean_sqi >= 0.8:
            out[i:j] = _filter_low_noise(seg, fs)
        elif mean_sqi >= 0.5:
            out[i:j] = _filter_mid_noise(seg, fs)
        else:
            out[i:j] = _filter_high_noise(seg, fs)

    return out


# ============================================================
# 3) ENVOLVENTE + DETECCIÓN
# ============================================================
def _compute_envelope(x: np.ndarray, fs: float) -> np.ndarray:
    """
    Envolvente simple basada en media móvil absoluta.
    """
    win = int(0.10 * fs)
    if win < 5: win = 5
    kernel = np.ones(win)
    env = signal.convolve(np.abs(x), kernel / win, mode="same")
    return env


def _detect_peaks(env: np.ndarray, fs: float) -> np.ndarray:
    """
    Detección básica sobre la envolvente:
    - Umbral por percentil 90
    - Refractario 200 ms
    """
    thr = np.percentile(env, 90)
    distance = int(0.20 * fs)

    peaks, _ = signal.find_peaks(env, height=thr, distance=distance)
    return peaks


# ============================================================
# 4) LIMPIEZA
# ============================================================
def _clean_rr(ecg: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    if len(peaks) < 2:
        return peaks

    peaks = np.sort(peaks)
    rr = np.diff(peaks)
    med = np.median(rr)
    if med < 5:
        return peaks

    keep = [peaks[0]]

    for i in range(1, len(peaks)):
        if (peaks[i] - keep[-1]) > 0.25 * med:   # evita dobles picos
            keep.append(peaks[i])

    return np.array(keep, int)


# ============================================================
# 5) API
# ============================================================
def run_dmacslite(ecg: np.ndarray, fs: float):
    """
    API para Erpintos:
      Devuelve (peaks_dmac, env_dmac)
    """
    if ecg is None or len(ecg) == 0:
        return np.array([], int), np.array([], float)

    ecg = np.asarray(ecg, float)

    # 1) SQI
    sqi = _compute_sqi(ecg, fs)

    # 2) Aplicar diccionario de filtros adaptativos
    x = _apply_dmacs(ecg, sqi, fs)

    # 3) Envolvente
    env = _compute_envelope(x, fs)

    # 4) Picos iniciales
    peaks = _detect_peaks(env, fs)

    # 5) Limpieza
    clean = _clean_rr(x, peaks, fs)

    return clean, env


def detect_r_peaks_dmacslite(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    API clásica: solo devolver los picos R.
    """
    peaks, _ = run_dmacslite(ecg, fs)
    return peaks