# dea_physics/impedance_monitor.py

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Optional

import numpy as np


# Estados posibles de los parches
PADS_OFF = "PADS_OFF"       # Parches no conectados / circuito abierto
CHECK_PADS = "CHECK_PADS"   # Contacto pobre / impedancia fuera de rango óptimo
PADS_OK = "PADS_OK"         # Todo correcto


@dataclass
class ImpedanceStatus:
    """
    Estado instantáneo del canal de impedancia.
    """
    raw_ohms: Optional[float]
    smoothed_ohms: Optional[float]
    pads_state: str
    is_valid: bool
    reason: str


class ImpedanceMonitor:
    """
    Monitor de impedancia torácica simplificado.

    - open_thr_ohms: por encima de esto, asumimos circuito abierto (parches sin poner).
    - min_ok_ohms / max_ok_ohms: rango "bueno" para parches colocados correctamente.
    - ema_alpha: suavizado exponencial para evitar saltos bruscos.
    - history_len: cuántas muestras almacenamos para diagnóstico (opcional).
    """

    def __init__(
        self,
        open_thr_ohms: float = 300.0,
        min_ok_ohms: float = 25.0,
        max_ok_ohms: float = 180.0,
        ema_alpha: float = 0.2,
        history_len: int = 20,
    ) -> None:
        self.open_thr_ohms = float(open_thr_ohms)
        self.min_ok_ohms = float(min_ok_ohms)
        self.max_ok_ohms = float(max_ok_ohms)
        self.ema_alpha = float(ema_alpha)

        self._ema_ohms: Optional[float] = None
        self.history = deque(maxlen=int(history_len))
        self._last_status: Optional[ImpedanceStatus] = None

    @property
    def last_status(self) -> Optional[ImpedanceStatus]:
        return self._last_status

    def _update_ema(self, value: float) -> float:
        if self._ema_ohms is None or not np.isfinite(self._ema_ohms):
            self._ema_ohms = float(value)
        else:
            self._ema_ohms = (
                self.ema_alpha * float(value)
                + (1.0 - self.ema_alpha) * self._ema_ohms
            )
        return self._ema_ohms

    def classify_impedance(self, ohms: Optional[float]) -> ImpedanceStatus:
        """
        Clasifica una lectura de impedancia (en Ohmios).
        """

        # Caso: lectura ausente o no numérica
        if ohms is None or not np.isfinite(ohms):
            status = ImpedanceStatus(
                raw_ohms=None,
                smoothed_ohms=self._ema_ohms,
                pads_state=PADS_OFF,
                is_valid=False,
                reason="NO_READING",
            )
            self._last_status = status
            return status

        raw = float(ohms)
        smoothed = self._update_ema(raw)
        self.history.append(raw)

        # Clasificación
        if smoothed >= self.open_thr_ohms:
            pads_state = PADS_OFF
            reason = "OPEN_CIRCUIT_OR_VERY_HIGH_IMPEDANCE"
            is_valid = False
        elif smoothed < self.min_ok_ohms:
            pads_state = CHECK_PADS
            reason = "IMPEDANCE_TOO_LOW (SHORT_OR_BAD_CONTACT)"
            is_valid = True
        elif smoothed > self.max_ok_ohms:
            pads_state = CHECK_PADS
            reason = "IMPEDANCE_TOO_HIGH (POOR_CONTACT)"
            is_valid = True
        else:
            pads_state = PADS_OK
            reason = "IMPEDANCE_IN_OPTIMAL_RANGE"
            is_valid = True

        status = ImpedanceStatus(
            raw_ohms=raw,
            smoothed_ohms=smoothed,
            pads_state=pads_state,
            is_valid=is_valid,
            reason=reason,
        )
        self._last_status = status
        return status

    def update(self, impedance_ohms: Optional[float]) -> ImpedanceStatus:
        """
        API principal: llamas a update() con la lectura de impedancia de esta ventana.
        """
        return self.classify_impedance(impedance_ohms)