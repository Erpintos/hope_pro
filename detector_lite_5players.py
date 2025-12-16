# detector_lite_5players.py
"""
Definición de 5 detectores "lite":
- PanTompkinsLite
- HamiltonLite
- NeurokitLite
- ChristovLite
- GilbertLite (meta-detector por votación)

Expone funciones tipo:
    detect_r_peaks_pantompkinslite(ecg, fs)
    detect_r_peaks_hamiltonlite(ecg, fs)
    detect_r_peaks_neurokitlite(ecg, fs)
    detect_r_peaks_christovlite(ecg, fs)
    detect_r_peaks_gilbertlite(ecg, fs)
"""

from typing import List, Tuple
import numpy as np
from scipy.signal import butter, lfilter
import neurokit2 as nk


# ----------------------------------------------------------------------
# Utilidades comunes
# ----------------------------------------------------------------------
def _butter_bandpass(lowcut: float, highcut: float, fs: int, order: int = 2):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def _moving_window_integration(x: np.ndarray, win_samples: int) -> np.ndarray:
    win_samples = max(1, int(win_samples))
    kernel = np.ones(win_samples, dtype=float) / float(win_samples)
    return np.convolve(x, kernel, mode="same")


def _find_local_maxima(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return np.array([], dtype=int)
    left = x[1:-1] > x[:-2]
    right = x[1:-1] >= x[2:]
    mask = left & right
    idx = np.where(mask)[0] + 1
    return idx


def _search_local_peak(raw_signal: np.ndarray, center: int, fs: int, width_ms: float = 80.0) -> int:
    half_win = int((width_ms / 1000.0) * fs / 2.0)
    ini = max(0, center - half_win)
    fin = min(len(raw_signal), center + half_win)
    if ini >= fin:
        return center
    segment = raw_signal[ini:fin]
    rel_idx = int(np.argmax(segment))
    return ini + rel_idx


# ----------------------------------------------------------------------
# PanTompkins "lite"
# ----------------------------------------------------------------------
class PanTompkinsLiteDetector:
    def __init__(self, fs: int = 360):
        self.fs = int(fs)
        self.b_bp, self.a_bp = _butter_bandpass(5.0, 15.0, self.fs, order=2)
        self.int_win = int(0.15 * self.fs)  # ~150 ms
        self.refrac = int(0.20 * self.fs)   # ~200 ms

    def procesar_secuencia(self, ecg: np.ndarray) -> List[int]:
        ecg = np.asarray(ecg, dtype=float).flatten()
        n = len(ecg)
        if n == 0:
            return []

        # 1) Bandpass
        y = lfilter(self.b_bp, self.a_bp, ecg)

        # 2) Derivada aproximada
        dy = np.diff(y, prepend=y[0])

        # 3) Cuadrado
        z = dy ** 2

        # 4) Integración ventana
        y_int = _moving_window_integration(z, self.int_win)

        # Umbral inicial (primeros 2 s)
        init_samples = min(n, int(2.0 * self.fs))
        seg = y_int[:init_samples]
        if init_samples < 10:
            return []

        noise_level = np.percentile(seg, 20)
        sig_level = np.percentile(seg, 80)
        spki = sig_level
        npki = noise_level
        th = npki + 0.25 * (spki - npki)

        r_peaks: List[int] = []
        last_r = -self.refrac
        candidate_idx = _find_local_maxima(y_int)

        for idx in candidate_idx:
            val = y_int[idx]
            if val >= th:
                if idx - last_r >= self.refrac:
                    r_idx = _search_local_peak(y, idx, self.fs, width_ms=80.0)
                    r_peaks.append(r_idx)
                    last_r = r_idx
                    spki = 0.125 * val + 0.875 * spki
                else:
                    npki = 0.125 * val + 0.875 * npki
            else:
                npki = 0.125 * val + 0.875 * npki
            th = npki + 0.25 * (spki - npki)

        return r_peaks


# ----------------------------------------------------------------------
# Hamilton lite
# ----------------------------------------------------------------------
class HamiltonLiteDetector:
    def __init__(self, fs: int = 360):
        self.fs = int(fs)
        self.b_bp, self.a_bp = _butter_bandpass(8.0, 16.0, self.fs, order=2)
        self.int_win = int(0.08 * self.fs)  # ~80 ms
        self.refrac = int(0.20 * self.fs)

    def procesar_secuencia(self, ecg: np.ndarray) -> List[int]:
        ecg = np.asarray(ecg, dtype=float).flatten()
        n = len(ecg)
        if n == 0:
            return []

        y = lfilter(self.b_bp, self.a_bp, ecg)
        dy = np.diff(y, prepend=y[0])
        z = np.abs(dy)
        y_int = _moving_window_integration(z, self.int_win)

        init_samples = min(n, int(2.0 * self.fs))
        seg = y_int[:init_samples]
        if init_samples < 10:
            return []

        noise_level = np.percentile(seg, 20)
        sig_level = np.percentile(seg, 80)
        spki = sig_level
        npki = noise_level
        th = npki + 0.25 * (spki - npki)

        r_peaks: List[int] = []
        last_r = -self.refrac
        candidate_idx = _find_local_maxima(y_int)

        for idx in candidate_idx:
            val = y_int[idx]
            if val >= th:
                if idx - last_r >= self.refrac:
                    r_idx = _search_local_peak(y, idx, self.fs, width_ms=80.0)
                    r_peaks.append(r_idx)
                    last_r = r_idx
                    spki = 0.125 * val + 0.875 * spki
                else:
                    npki = 0.125 * val + 0.875 * npki
            else:
                npki = 0.125 * val + 0.875 * npki
            th = npki + 0.25 * (spki - npki)

        return r_peaks


# ----------------------------------------------------------------------
# Neurokit lite (wrapper)
# ----------------------------------------------------------------------
class NeurokitLiteDetector:
    def __init__(self, fs: int = 360):
        self.fs = int(fs)

    def procesar_secuencia(self, ecg: np.ndarray) -> List[int]:
        ecg = np.asarray(ecg, dtype=float).flatten()
        if ecg.size == 0:
            return []
        signals, info = nk.ecg_peaks(ecg, sampling_rate=self.fs, correct_artifacts=False)
        r_peaks = info.get("ECG_R_Peaks", [])
        return [int(i) for i in r_peaks]


# ----------------------------------------------------------------------
# Christov lite
# ----------------------------------------------------------------------
class ChristovLiteDetector:
    def __init__(self, fs: int = 360):
        self.fs = int(fs)
        self.b_bp, self.a_bp = _butter_bandpass(5.0, 25.0, self.fs, order=2)
        self.int_win = int(0.10 * self.fs)  # ~100 ms
        self.refrac = int(0.20 * self.fs)

    def procesar_secuencia(self, ecg: np.ndarray) -> List[int]:
        ecg = np.asarray(ecg, dtype=float).flatten()
        n = len(ecg)
        if n == 0:
            return []

        y = lfilter(self.b_bp, self.a_bp, ecg)
        dy = np.diff(y, prepend=y[0])
        z = np.abs(dy)
        y_int = _moving_window_integration(z, self.int_win)

        init_samples = min(n, int(3.0 * self.fs))
        seg = y_int[:init_samples]
        if init_samples < 10:
            return []

        q25, q75 = np.percentile(seg, [25, 75])
        iqr = q75 - q25
        low = q25 - 1.5 * iqr
        high = q75 + 1.5 * iqr
        seg_f = seg[(seg >= low) & (seg <= high)]
        if seg_f.size < 0.5 * init_samples:
            seg_f = seg

        noise_level = np.percentile(seg_f, 20)
        sig_level = np.percentile(seg_f, 80)
        spki = sig_level
        npki = noise_level
        th = npki + 0.35 * (spki - npki)

        r_peaks: List[int] = []
        last_r = -self.refrac
        candidate_idx = _find_local_maxima(y_int)

        for idx in candidate_idx:
            val = y_int[idx]
            if val >= th:
                if idx - last_r >= self.refrac:
                    r_idx = _search_local_peak(y, idx, self.fs, width_ms=80.0)
                    r_peaks.append(r_idx)
                    last_r = r_idx
                    spki = 0.125 * val + 0.875 * spki
                else:
                    npki = 0.125 * val + 0.875 * npki
            else:
                npki = 0.125 * val + 0.875 * npki
            th = npki + 0.35 * (spki - npki)

        return r_peaks


# ----------------------------------------------------------------------
# GilbertLite: meta-detector por votación
# ----------------------------------------------------------------------
class GilbertLiteDetector:
    """
    Combina Pan, Hamilton, Neurokit y Christov mediante votación.
    Acepta un pico si al menos 'vote_k' detectores lo marcan cerca.
    """

    def __init__(self, fs: int = 360, vote_k: int = 3, tol_ms: float = 80.0):
        self.fs = int(fs)
        self.vote_k = vote_k
        self.tol_samples = int((tol_ms / 1000.0) * self.fs)

        self.pan = PanTompkinsLiteDetector(fs=self.fs)
        self.ham = HamiltonLiteDetector(fs=self.fs)
        self.nk = NeurokitLiteDetector(fs=self.fs)
        self.ch = ChristovLiteDetector(fs=self.fs)

    def _merge_by_voting(
        self,
        peaks_pan: np.ndarray,
        peaks_ham: np.ndarray,
        peaks_nk: np.ndarray,
        peaks_ch: np.ndarray,
    ) -> np.ndarray:
        peaks_pan = np.sort(peaks_pan.astype(int))
        peaks_ham = np.sort(peaks_ham.astype(int))
        peaks_nk = np.sort(peaks_nk.astype(int))
        peaks_ch = np.sort(peaks_ch.astype(int))

        all_peaks: List[Tuple[int, int]] = []
        for p in peaks_pan:
            all_peaks.append((int(p), 0))
        for p in peaks_ham:
            all_peaks.append((int(p), 1))
        for p in peaks_nk:
            all_peaks.append((int(p), 2))
        for p in peaks_ch:
            all_peaks.append((int(p), 3))

        if not all_peaks:
            return np.array([], dtype=int)

        all_peaks.sort(key=lambda x: x[0])

        merged_peaks: List[int] = []
        current_cluster_positions: List[int] = []
        current_cluster_detectors: set = set()
        last_pos: int | None = None

        def flush_cluster():
            if not current_cluster_positions:
                return
            if len(current_cluster_detectors) >= self.vote_k:
                median_pos = int(np.median(current_cluster_positions))
                merged_peaks.append(median_pos)

        for pos, det_id in all_peaks:
            if last_pos is None:
                current_cluster_positions = [pos]
                current_cluster_detectors = {det_id}
                last_pos = pos
                continue

            if abs(pos - last_pos) <= self.tol_samples:
                current_cluster_positions.append(pos)
                current_cluster_detectors.add(det_id)
                last_pos = pos
            else:
                flush_cluster()
                current_cluster_positions = [pos]
                current_cluster_detectors = {det_id}
                last_pos = pos

        flush_cluster()

        return np.array(sorted(merged_peaks), dtype=int)

    def procesar_secuencia(self, ecg: np.ndarray) -> List[int]:
        ecg = np.asarray(ecg, dtype=float).ravel()

        peaks_pan = np.array(self.pan.procesar_secuencia(ecg), dtype=int)
        peaks_ham = np.array(self.ham.procesar_secuencia(ecg), dtype=int)
        peaks_nk = np.array(self.nk.procesar_secuencia(ecg), dtype=int)
        peaks_ch = np.array(self.ch.procesar_secuencia(ecg), dtype=int)

        merged = self._merge_by_voting(peaks_pan, peaks_ham, peaks_nk, peaks_ch)
        return merged.tolist()


# ----------------------------------------------------------------------
# Wrappers tipo función
# ----------------------------------------------------------------------
def detect_r_peaks_pantompkinslite(ecg: np.ndarray, fs: int) -> np.ndarray:
    det = PanTompkinsLiteDetector(fs=fs)
    return np.asarray(det.procesar_secuencia(ecg), dtype=int)


def detect_r_peaks_hamiltonlite(ecg: np.ndarray, fs: int) -> np.ndarray:
    det = HamiltonLiteDetector(fs=fs)
    return np.asarray(det.procesar_secuencia(ecg), dtype=int)


def detect_r_peaks_neurokitlite(ecg: np.ndarray, fs: int) -> np.ndarray:
    det = NeurokitLiteDetector(fs=fs)
    return np.asarray(det.procesar_secuencia(ecg), dtype=int)


def detect_r_peaks_christovlite(ecg: np.ndarray, fs: int) -> np.ndarray:
    det = ChristovLiteDetector(fs=fs)
    return np.asarray(det.procesar_secuencia(ecg), dtype=int)


def detect_r_peaks_gilbertlite(ecg: np.ndarray, fs: int) -> np.ndarray:
    det = GilbertLiteDetector(fs=fs)
    return np.asarray(det.procesar_secuencia(ecg), dtype=int)