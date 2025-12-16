# -*- coding: utf-8 -*-
"""
PINTOS-DEA – Motor de decisión con DEUDA de shock (versión sencilla)

Uso:
    from engine_debt_v1 import PintosDEAEngineDebtV1

    eng = PintosDEAEngineDebtV1(fs=250.0)

    for p in lista_probabilidades:
        state = eng.update(p_shock=p)
        print(state)
"""

from collections import deque
from typing import Dict, Any

import numpy as np


class PintosDEAEngineDebtV1:
    """
    Motor de Decisión PINTOS-DEA (Versión Híbrida con Deuda de Shock).

    RUTA A (CLÁSICA):
        - Decide SHOCK si el shock_ratio >= shock_ratio_th

    RUTA B (DEUDA):
        - Si estamos en zona gris (ratio >= min_ratio_debt)
        - Y la deuda media ponderada >= thr_debt_avg
        - Y hay suficientes ventanas recientes "fuertes"
        => también dispara SHOCK_ADVISED
    """

    def __init__(
        self,
        fs: float,
        # --- Umbrales clásicos ---
        thr_shock: float = 0.40,        # Umbral binario por ventana (RF balanced v4)
        shock_ratio_th: float = 0.35,   # Ratio para SHOCK por ruta A

        # --- Umbrales Deuda (ruta B) ---
        p_base_debt: float = 0.45,      # Nivel base "seguro"
        min_ratio_debt: float = 0.25,   # Ratio mínimo para considerar ruta B
        thr_debt_avg: float = 0.14,     # Deuda media para disparar ruta B

        # --- Memoria / requerimientos de ventanas fuertes ---
        history_len: int = 5,           # Nº de ventanas en memoria (~20 s si win=8, step=4)
        strong_recent_n: int = 2,       # Nº mín. de ventanas recientes fuertes
        strong_recent_thr: float = 0.50 # p_shock para considerar ventana "fuerte"
    ):
        self.fs = float(fs)

        # Ruta A clásica
        self.thr_shock = float(thr_shock)
        self.shock_ratio_th = float(shock_ratio_th)

        # Ruta B – deuda
        self.p_base_debt = float(p_base_debt)
        self.min_ratio_debt = float(min_ratio_debt)
        self.thr_debt_avg = float(thr_debt_avg)

        # Memoria
        self.history_len = int(history_len)
        self.shock_flags = deque(maxlen=self.history_len)    # 0/1
        self.proba_history = deque(maxlen=self.history_len)  # probabilidades crudas

        # Filtro de ventanas fuertes (anti-FP en MITBIH)
        self.strong_recent_n = int(strong_recent_n)
        self.strong_recent_thr = float(strong_recent_thr)

        # Estado
        self.state: Dict[str, Any] = {
            "decision": "NO_SHOCK",
            "reason": "INIT",
            "metrics": {},
        }

    # -------------------------------------------------------
    #   DEUDA
    # -------------------------------------------------------
    def _calculate_debt_avg(self) -> float:
        """
        Deuda media ponderada:
          - Solo suma exceso por encima de p_base_debt.
          - Pesa más las ventanas recientes.
        """
        if not self.proba_history:
            return 0.0

        probas = np.asarray(self.proba_history, dtype=float)

        # Exceso sobre nivel base
        # p < base -> 0, p > base -> p - base
        rates = np.maximum(0.0, probas - self.p_base_debt)

        n = len(rates)
        if n == 1:
            return float(rates[0])

        # Pesos por recencia (ej: para n=5 -> [0.6, 0.7, 0.8, 0.9, 1.0])
        weights = np.linspace(0.6, 1.0, n)

        debt_avg = float(np.sum(rates * weights) / np.sum(weights))
        return debt_avg

    def _count_strong_recent(self) -> int:
        """
        Cuenta cuántas de las últimas ventanas tienen p_shock >= strong_recent_thr.
        Se usa como filtro de estabilidad para la ruta B.
        """
        if not self.proba_history:
            return 0

        recent = list(self.proba_history)[-self.strong_recent_n :]
        recent = np.asarray(recent, dtype=float)
        return int(np.sum(recent >= self.strong_recent_thr))

    # -------------------------------------------------------
    #   UPDATE
    # -------------------------------------------------------
    def reset(self) -> None:
        """Resetea toda la memoria del episodio."""
        self.shock_flags.clear()
        self.proba_history.clear()
        self.state = {
            "decision": "NO_SHOCK",
            "reason": "RESET",
            "metrics": {},
        }

    def update(self, p_shock: float, impedance_ohms: float | None = None) -> Dict[str, Any]:
        """
        Actualiza el estado con una nueva ventana.

        Parámetros:
            p_shock: probabilidad de shock de la ventana (RF/XGB/CNN fused o solo RF).
            impedance_ohms: reservado para futuras reglas físicas (no usado aquí).

        Devuelve:
            dict con:
                - decision: "SHOCK_ADVISED" / "NO_SHOCK"
                - reason: texto corto explicando ruta
                - metrics: métricas auxiliares (ratio, deuda, etc.)
        """
        p_shock = float(p_shock)

        # 1) Actualizar historiales
        self.proba_history.append(p_shock)
        flag = 1 if p_shock >= self.thr_shock else 0
        self.shock_flags.append(flag)

        # 2) Métricas base
        n = len(self.shock_flags)
        shock_ratio = float(sum(self.shock_flags) / n) if n > 0 else 0.0
        debt_avg = self._calculate_debt_avg()
        strong_recent = self._count_strong_recent()

        decision = "NO_SHOCK"
        reason = "MONITORING"

        # ---------------------------------------------------
        # RUTA A: criterio clásico por ratio
        # ---------------------------------------------------
        if shock_ratio >= self.shock_ratio_th:
            decision = "SHOCK_ADVISED"
            reason = f"ROUTE_A_RATIO ({shock_ratio:.2f} ≥ {self.shock_ratio_th:.2f})"

        else:
            # ---------------------------------------------------
            # RUTA B: deuda + zona gris + ventanas fuertes
            # ---------------------------------------------------
            in_gray_zone = shock_ratio >= self.min_ratio_debt
            debt_high = debt_avg >= self.thr_debt_avg
            strong_ok = strong_recent >= self.strong_recent_n

            if in_gray_zone and debt_high and strong_ok:
                decision = "SHOCK_ADVISED"
                reason = (
                    "ROUTE_B_DEBT("
                    f"ratio={shock_ratio:.2f}, "
                    f"debt={debt_avg:.3f}, "
                    f"strong_recent={strong_recent}"
                    ")"
                )

        # Guardar estado
        self.state["decision"] = decision
        self.state["reason"] = reason
        self.state["metrics"] = {
            "p_shock": p_shock,
            "shock_ratio": shock_ratio,
            "debt_avg": debt_avg,
            "strong_recent": strong_recent,
            "history_len": n,
        }

        return self.state