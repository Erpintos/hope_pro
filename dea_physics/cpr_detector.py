# dea_physics/cpr_detector.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import welch


@dataclass
class CPRStatus:
    """
    Resultado de la detección de RCP en una ventana.
    """
    cpr_active: bool
    rate_cpm: Optional[float]
    confidence: float
    reason: str


class CPRDetector:
    """
    Detector sencillo de RCP a partir de la señal de impedancia torácica.

    Idea:
    - La RCP introduce un componente casi periódico en 1–3 Hz (60–180 cpm).
    - Miramos el espectro (Welch) en esa banda y comparamos potencia vs fuera de banda.
    """

    def __init__(
        self,
        min_cpm: float = 60.0,
        max_cpm: float = 140.0,
        min_power_ratio: float = 5.0,
        min_std: float = 0.02,
    ) -> None:
        """
        min_cpm / max_cpm: rango de compresiones por minuto considerado “válido”.
        min_power_ratio: cuánta más potencia debe haber en la banda de RCP frente al resto.
        min_std: si la desviación estándar de la señal es menor a esto, asumimos “sin movimiento”.
        """
        self.min_cpm = float(min_cpm)
        self.max_cpm = float(max_cpm)
        self.min_power_ratio = float(min_power_ratio)
        self.min_std = float(min_std)

    def detect_from_impedance(
        self,
        imp_segment: np.ndarray,
        fs: float,
    ) -> CPRStatus:
        """
        Detecta RCP usando un segmento de impedancia (en Ohmios) y su frecuencia de muestreo fs.
        """

        sig = np.asarray(imp_segment, dtype=float)
        if sig.size < int(fs * 2):  # menos de 2s → muy poca info
            return CPRStatus(
                cpr_active=False,
                rate_cpm=None,
                confidence=0.0,
                reason="SEGMENT_TOO_SHORT",
            )

        # Quitamos la media para centrarnos en variaciones
        sig = sig - np.mean(sig)

        std = float(np.std(sig))
        if not np.isfinite(std) or std < self.min_std:
            return CPRStatus(
                cpr_active=False,
                rate_cpm=None,
                confidence=0.0,
                reason="LOW_VARIABILITY",
            )

        # Welch para estimar espectro
        f, Pxx = welch(sig, fs=fs, nperseg=min(1024, sig.size))
        f = np.asarray(f)
        Pxx = np.asarray(Pxx)

        if f.size == 0 or Pxx.size == 0:
            return CPRStatus(
                cpr_active=False,
                rate_cpm=None,
                confidence=0.0,
                reason="INVALID_SPECTRUM",
            )

        # Banda de RCP en Hz
        band_min_hz = self.min_cpm / 60.0
        band_max_hz = self.max_cpm / 60.0

        band_mask = (f >= band_min_hz) & (f <= band_max_hz)
        if not np.any(band_mask):
            return CPRStatus(
                cpr_active=False,
                rate_cpm=None,
                confidence=0.0,
                reason="NO_BAND_MATCH",
            )

        band_freqs = f[band_mask]
        band_power = Pxx[band_mask]

        # Frecuencia dominante en la banda
        peak_idx = int(np.argmax(band_power))
        peak_freq = float(band_freqs[peak_idx])
        peak_cpm = peak_freq * 60.0

        # Potencia en banda vs fuera de banda
        total_power = float(np.sum(Pxx) + 1e-12)
        band_pow_sum = float(np.sum(band_power))
        out_band_pow = max(total_power - band_pow_sum, 1e-12)
        power_ratio = band_pow_sum / out_band_pow

        if power_ratio >= self.min_power_ratio:
            # CPR detectada
            # Confidence normalizada = tanh(power_ratio / min_power_ratio)
            conf = float(np.tanh(power_ratio / self.min_power_ratio))
            return CPRStatus(
                cpr_active=True,
                rate_cpm=peak_cpm,
                confidence=conf,
                reason="CPR_DETECTED",
            )
        else:
            return CPRStatus(
                cpr_active=False,
                rate_cpm=None,
                confidence=float(power_ratio / self.min_power_ratio),
                reason="BAND_POWER_TOO_LOW",
            )