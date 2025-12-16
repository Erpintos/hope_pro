# dea_core/engine_sincnn_v4.py
# -*- coding: utf-8 -*-

"""
PINTOS-DEA ENGINE V4 (sin CNN, pero CNN-ready)
---------------------------------------------

Motor simplificado para decisión de choque basado en:
  - Ensemble lineal de modelos (RF/XGB/CNN).
  - Persistencia de ventanas "shock" (ratio).
  - Deuda de shock (riesgo acumulado en zona gris).

Rutas de decisión:
  Ruta A (clásica):
    - Si shock_ratio >= shock_ratio_th
      => decision = "SHOCK_ADVISED"

  Ruta B (deuda):
    - Si shock_ratio >= min_ratio_debt
      Y debt_weighted >= thr_debt_avg
      => decision = "SHOCK_ADVISED"

Salida principal (state.to_dict()):
  - decision: "SHOCK_ADVISED" / "NO_SHOCK"
  - reason: texto explicativo (ROUTE_A / ROUTE_B / MONITORING)
  - shock_ratio, debt_simple, debt_weighted, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict
from collections import deque

import numpy as np


@dataclass
class PintosDEAEngineV4Config:
    fs: float
    # Pesos de modelos
    w_rf: float = 1.0
    w_xgb: float = 0.0
    w_cnn: float = 0.0

    # Thresholds a nivel de ventana / episodio (Ruta A)
    p_th: float = 0.40               # umbral prob. ensemble por ventana
    min_consecutive_shock: int = 3   # nº mín. de ventanas SHOCK seguidas (para window_decision)
    min_windows_for_decision: int = 3
    shock_ratio_th: float = 0.35     # ratio mín. global de ventanas SHOCK (Ruta A)

    # Parámetros de DEUDA (Ruta B)
    p_base_debt: float = 0.40        # prob. base "segura"
    min_ratio_debt: float = 0.25     # ratio mín. para considerar deuda
    thr_debt_avg: float = 0.12       # deuda media mínima para disparar shock por Ruta B

    # Historial
    history_len: int = 5             # nº de ventanas usadas para deuda (~20 s si ventanas de 4 s)


@dataclass
class PintosDEAEngineV4State:
    # Contadores
    n_windows: int = 0
    n_shock_windows: int = 0
    consecutive_shock_windows: int = 0

    # Últimos valores de probas
    last_p_rf: float = 0.0
    last_p_xgb: float = 0.0
    last_p_cnn: float = 0.0
    last_p_ensemble: float = 0.0

    # Decisiones a nivel ventana / episodio
    window_shock: bool = False                 # flag binario (p_ensemble >= p_th)
    window_decision: str = "NO_SHOCK"          # "SHOCK" / "NO_SHOCK"
    decision: str = "NO_SHOCK"                 # "SHOCK_ADVISED" / "NO_SHOCK"
    reason: str = "INIT"

    # Métrica global
    shock_ratio: float = 0.0

    # Deuda de shock
    debt_simple: float = 0.0                  # suma ponderada de excesos (p - p_base)+
    debt_weighted: float = 0.0                # deuda media ponderada (la que usamos para decidir)
    history_len: int = 0                      # nº de ventanas usadas para deuda

    def to_dict(self) -> Dict:
        return {
            "n_windows": int(self.n_windows),
            "n_shock_windows": int(self.n_shock_windows),
            "consecutive_shock_windows": int(self.consecutive_shock_windows),
            "shock_ratio": float(self.shock_ratio),
            "p_rf": float(self.last_p_rf),
            "p_xgb": float(self.last_p_xgb),
            "p_cnn": float(self.last_p_cnn),
            "p_ensemble": float(self.last_p_ensemble),
            "window_shock": bool(self.window_shock),
            "window_decision": self.window_decision,
            "decision": self.decision,
            "reason": self.reason,
            "debt_simple": float(self.debt_simple),
            "debt_weighted": float(self.debt_weighted),
            "history_len": int(self.history_len),
        }


class PintosDEAEngineV4:
    """
    Motor PINTOS-DEA V4 (sin CNN, pero listo para integrarla).

    Uso típico:
        engine = PintosDEAEngineV4(fs=250, w_rf=1.0, w_xgb=0.0, w_cnn=0.0)
        state = engine.update(
            segment=segment,
            p_rf=p_rf,
            p_xgb=0.0,
            p_cnn=0.0,
            impedance_ohms=None,
            impedance_trace=None,
            cpr_active=False,
            cpr_rate_cpm=None,
            phase="ANALYSIS",
        )
        # state es un dict con:
        #   - window_decision: "SHOCK"/"NO_SHOCK"
        #   - decision: "SHOCK_ADVISED"/"NO_SHOCK"
        #   - shock_ratio, deuda, etc.
    """

    def __init__(
        self,
        fs: float,
        w_rf: float = 1.0,
        w_xgb: float = 0.0,
        w_cnn: float = 0.0,
        p_th: float = 0.40,
        min_consecutive_shock: int = 3,
        min_windows_for_decision: int = 3,
        shock_ratio_th: float = 0.35,
        p_base_debt: float = 0.40,
        min_ratio_debt: float = 0.25,
        thr_debt_avg: float = 0.12,
        history_len: int = 5,
    ):
        self.config = PintosDEAEngineV4Config(
            fs=float(fs),
            w_rf=float(w_rf),
            w_xgb=float(w_xgb),
            w_cnn=float(w_cnn),
            p_th=float(p_th),
            min_consecutive_shock=int(min_consecutive_shock),
            min_windows_for_decision=int(min_windows_for_decision),
            shock_ratio_th=float(shock_ratio_th),
            p_base_debt=float(p_base_debt),
            min_ratio_debt=float(min_ratio_debt),
            thr_debt_avg=float(thr_debt_avg),
            history_len=int(history_len),
        )
        self.state = PintosDEAEngineV4State()

        # Historiales
        self._proba_history = deque(maxlen=self.config.history_len)  # probas crudas ensemble
        self._shock_flags = deque(maxlen=self.config.history_len)    # flags 0/1

    # ------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------

    def reset(self) -> None:
        """Resetea todo el estado interno del episodio."""
        self.state = PintosDEAEngineV4State()
        self._proba_history.clear()
        self._shock_flags.clear()

    # ------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------

    def _compute_ensemble(self, p_rf: float, p_xgb: float, p_cnn: float) -> float:
        cfg = self.config

        # Normalizar pesos por si acaso
        w_sum = cfg.w_rf + cfg.w_xgb + cfg.w_cnn
        if w_sum <= 0.0:
            w_rf, w_xgb, w_cnn = 1.0, 0.0, 0.0
        else:
            w_rf = cfg.w_rf / w_sum
            w_xgb = cfg.w_xgb / w_sum
            w_cnn = cfg.w_cnn / w_sum

        p_ens = (
            w_rf * float(p_rf) +
            w_xgb * float(p_xgb) +
            w_cnn * float(p_cnn)
        )

        # Clip numérico por seguridad
        if p_ens < 0.0:
            p_ens = 0.0
        elif p_ens > 1.0:
            p_ens = 1.0

        return float(p_ens)

    def _update_debt(self, p_ensemble: float) -> None:
        """
        Actualiza la deuda de shock basándose en el historial de probabilidades
        de ensemble. Solo cuenta el exceso sobre p_base_debt.
        """
        cfg = self.config
        st = self.state

        self._proba_history.append(float(p_ensemble))

        if not self._proba_history:
            st.debt_simple = 0.0
            st.debt_weighted = 0.0
            st.history_len = 0
            return

        probas = np.asarray(self._proba_history, dtype=float)
        # Exceso sobre la base "segura"
        rates = np.maximum(0.0, probas - cfg.p_base_debt)
        n = len(rates)

        if n == 0 or np.all(rates == 0.0):
            st.debt_simple = 0.0
            st.debt_weighted = 0.0
            st.history_len = n
            return

        if n == 1:
            debt_simple = float(rates[0])
            debt_weighted = float(rates[0])
        else:
            # Pesos lineales crecientes hacia lo reciente
            weights = np.linspace(0.6, 1.0, n, dtype=float)
            debt_simple = float(np.sum(rates * weights))
            debt_weighted = float(debt_simple / np.sum(weights))

        st.debt_simple = debt_simple
        st.debt_weighted = debt_weighted
        st.history_len = n

    # ------------------------------------------------------------
    # UPDATE PRINCIPAL
    # ------------------------------------------------------------

    def update(
        self,
        segment,                      # np.ndarray (no se usa aquí, se mantiene por compatibilidad API)
        p_rf: float,
        p_xgb: float = 0.0,
        p_cnn: float = 0.0,
        impedance_ohms: Optional[float] = None,
        impedance_trace=None,
        cpr_active: bool = False,
        cpr_rate_cpm: Optional[float] = None,
        phase: str = "ANALYSIS",
    ) -> Dict:
        """
        Actualiza el motor con una nueva ventana.

        phase:
            - "ANALYSIS": fase de análisis normal (ritmo, decisión de choque)
            - Otras fases: por ahora devolvemos el último estado tal cual.
        """
        # De momento la lógica solo se aplica en ANALYSIS
        if phase != "ANALYSIS":
            return self.state.to_dict()

        cfg = self.config
        st = self.state

        # Guardar últimas probabilidades
        st.last_p_rf = float(p_rf)
        st.last_p_xgb = float(p_xgb)
        st.last_p_cnn = float(p_cnn)

        # Ensemble lineal (RF/XGB/CNN)
        p_ens = self._compute_ensemble(p_rf, p_xgb, p_cnn)
        st.last_p_ensemble = p_ens

        # Actualizar deuda
        self._update_debt(p_ens)

        # --- Nivel ventana: flag binario ---
        is_shock_window = p_ens >= cfg.p_th
        st.window_shock = bool(is_shock_window)

        st.n_windows += 1
        if is_shock_window:
            st.n_shock_windows += 1
            st.consecutive_shock_windows += 1
        else:
            st.consecutive_shock_windows = 0

        # Decisión ventana (más estricta: requiere N consecutivas)
        if is_shock_window and st.consecutive_shock_windows >= cfg.min_consecutive_shock:
            st.window_decision = "SHOCK"
        else:
            st.window_decision = "NO_SHOCK"

        # --- Nivel paciente/episodio ---
        if st.n_windows > 0:
            st.shock_ratio = st.n_shock_windows / float(st.n_windows)
        else:
            st.shock_ratio = 0.0

        # --- Árbol de decisión: Ruta A (ratio) y Ruta B (deuda) ---
        decision = "NO_SHOCK"
        reason = "MONITORING"

        # Ruta A: criterio clásico por ratio
        if (
            st.n_windows >= cfg.min_windows_for_decision
            and st.shock_ratio >= cfg.shock_ratio_th
        ):
            decision = "SHOCK_ADVISED"
            reason = f"ROUTE_A_RATIO ({st.shock_ratio:.3f} >= {cfg.shock_ratio_th:.2f})"

        # Ruta B: deuda en zona gris
        elif (
            st.n_windows >= cfg.min_windows_for_decision
            and st.shock_ratio >= cfg.min_ratio_debt
            and st.debt_weighted >= cfg.thr_debt_avg
        ):
            decision = "SHOCK_ADVISED"
            reason = (
                f"ROUTE_B_DEBT (ratio={st.shock_ratio:.3f}, "
                f"debt={st.debt_weighted:.3f} >= {cfg.thr_debt_avg:.3f})"
            )

        st.decision = decision
        st.reason = reason

        return st.to_dict()