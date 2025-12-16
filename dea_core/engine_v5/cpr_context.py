# dea_core/engine_v5/cpr_context.py

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.signal import welch


@dataclass
class CPRContextConfig:
    fs_imp: float = 50.0          # Hz del canal de impedancia
    min_cpr_bpm: float = 80.0     # límite inferior compresiones/min
    max_cpr_bpm: float = 140.0    # límite superior compresiones/min
    min_snr: float = 0.25         # SNR mínima para decir "hay RCP"
    min_len_sec: float = 1.5      # longitud mínima de ventana en segundos


class CPRContext:
    """
    Detector de RCP basado en espectro de impedancia.
    Busca un pico dominante en 80–140 cpm y evalúa SNR.
    """

    def __init__(self, config: Optional[CPRContextConfig] = None):
        self.config = config or CPRContextConfig()

    def analyze(self, z_segment: np.ndarray) -> Dict[str, float]:
        """
        Analiza un segmento de impedancia y devuelve:
          - active: bool (se detecta RCP)
          - snr: float (relación potencia banda CPR / total)
          - peak_hz: float o None
          - bpm: float o None
        """
        z = np.asarray(z_segment, dtype=float)
        n = len(z)

        if n < int(self.config.fs_imp * self.config.min_len_sec):
            return {"active": False, "snr": 0.0, "peak_hz": None, "bpm": None}

        # Centrar y normalizar de forma suave
        z = z - np.mean(z)
        std = np.std(z)
        if std > 1e-6:
            z = z / std

        # PSD con Welch
        f, Pxx = welch(
            z,
            fs=self.config.fs_imp,
            nperseg=min(256, n),
            noverlap=None,
            detrend="constant",
        )

        power_total = np.trapz(Pxx, f) + 1e-12

        # Banda de compresiones en Hz
        min_hz = self.config.min_cpr_bpm / 60.0
        max_hz = self.config.max_cpr_bpm / 60.0
        mask = (f >= min_hz) & (f <= max_hz)

        if not np.any(mask):
            return {"active": False, "snr": 0.0, "peak_hz": None, "bpm": None}

        band_f = f[mask]
        band_P = Pxx[mask]

        power_cpr = np.trapz(band_P, band_f)
        snr = float(power_cpr / power_total)

        # Pico dentro de la banda
        idx_max = int(np.argmax(band_P))
        peak_hz = float(band_f[idx_max])
        bpm = peak_hz * 60.0

        active = snr >= self.config.min_snr

        return {
            "active": active,
            "snr": snr,
            "peak_hz": peak_hz,
            "bpm": bpm,
        }