# dea_core/engine_sincnn_v5.py
# -*- coding: utf-8 -*-

"""
PINTOS-DEA ENGINE V5 (sin CNN obligatoria)
------------------------------------------
Motor de decisión de choque basado en:

  - Ensemble de modelos: RF / XGB / CNN (pesos configurables).
  - Decisión a nivel ventana: p_ensemble >= p_th -> ventana shock.
  - Decisión a nivel episodio:
        * Ruta A (clásica): shock_ratio >= shock_ratio_th
        * Ruta B (deuda):   ratio en zona gris + deuda alta

La "deuda" captura evidencia sub-umbral repetida (p cercanas al umbral).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict
from collections import deque

import numpy as np


@dataclass
class PintosDEAEngineV5Config:
    fs: float

    # Pesos de modelos
    w_rf: float = 1.0
    w_xgb: float = 0.0
    w_cnn: float = 0.0

    # Ventana / episodio
    p_th: float = 0.40              # umbral prob. por ventana
    shock_ratio_th: float = 0.35    # Ruta A
    min_windows_for_decision: int = 3

    # Deuda (Ruta B)
    p_base_debt: float = 0.40       # base "segura"
    min_ratio_debt: float = 0.25    # ratio mínimo para activar deuda
    thr_debt_avg: float = 0.12      # deuda ponderada para disparar
    debt_history_len: int = 10      # cuántas ventanas miramos hacia atrás
    strong_p_th: float = 0.75       # ventana "muy shock"
    min_strong_last: int = 2        # nº mínimo de fuertes en últimas N para aplicar deuda


@dataclass
class PintosDEAEngineV5State:
    # Contadores
    n_windows: int = 0
    n_shock_windows: int = 0

    # Últimos valores
    last_p_rf: float = 0.0
    last_p_xgb: float = 0.0
    last_p_cnn: float = 0.0
    last_p_ensemble: float = 0.0

    # Flags / razones
    window_shock: bool = False
    window_decision: str = "NO_SHOCK"   # "SHOCK" / "NO_SHOCK"
    decision: str = "NO_SHOCK"          # "SHOCK_ADVISED" / "NO_SHOCK"
    reason: str = "INIT"

    # Métricas globales
    shock_ratio: float = 0.0
    debt_simple: float = 0.0
    debt_weighted: float = 0.0
    n_strong_last: int = 0

    def to_dict(self) -> Dict:
        return {
            "n_windows": int(self.n_windows),
            "n_shock_windows": int(self.n_shock_windows),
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
            "n_strong_last": int(self.n_strong_last),
        }


class PintosDEAEngineV5:
    """
    Motor PINTOS-DEA V5 (sin CNN obligatoria).

    Uso típico en validación:
        engine = PintosDEAEngineV5(fs=250, w_rf=1.0, w_xgb=0.0, w_cnn=0.0)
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
    """

    def __init__(
        self,
        fs: float,
        w_rf: float = 1.0,
        w_xgb: float = 0.0,
        w_cnn: float = 0.0,
        p_th: float = 0.40,
        shock_ratio_th: float = 0.35,
        min_windows_for_decision: int = 3,
        p_base_debt: float = 0.40,
        min_ratio_debt: float = 0.25,
        thr_debt_avg: float = 0.12,
        debt_history_len: int = 10,
        strong_p_th: float = 0.75,
        min_strong_last: int = 2,
    ):
        self.config = PintosDEAEngineV5Config(
            fs=fs,
            w_rf=w_rf,
            w_xgb=w_xgb,
            w_cnn=w_cnn,
            p_th=p_th,
            shock_ratio_th=shock_ratio_th,
            min_windows_for_decision=min_windows_for_decision,
            p_base_debt=p_base_debt,
            min_ratio_debt=min_ratio_debt,
            thr_debt_avg=thr_debt_avg,
            debt_history_len=debt_history_len,
            strong_p_th=strong_p_th,
            min_strong_last=min_strong_last,
        )

        # Normalizar pesos
        w_sum = self.config.w_rf + self.config.w_xgb + self.config.w_cnn
        if w_sum <= 0:
            self.config.w_rf, self.config.w_xgb, self.config.w_cnn = 1.0, 0.0, 0.0
        else:
            self.config.w_rf /= w_sum
            self.config.w_xgb /= w_sum
            self.config.w_cnn /= w_sum

        self.state = PintosDEAEngineV5State()

        # Historial
        self._proba_history = deque(maxlen=self.config.debt_history_len)
        self._strong_history = deque(maxlen=self.config.debt_history_len)

    # ------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------

    def reset(self) -> None:
        self.state = PintosDEAEngineV5State()
        self._proba_history.clear()
        self._strong_history.clear()

    # ------------------------------------------------------------
    # Internos
    # ------------------------------------------------------------

    def _fuse_proba(self, p_rf: float, p_xgb: float, p_cnn: float) -> float:
        cfg = self.config
        p = (
            cfg.w_rf * float(p_rf)
            + cfg.w_xgb * float(p_xgb)
            + cfg.w_cnn * float(p_cnn)
        )
        if p < 0.0:
            p = 0.0
        elif p > 1.0:
            p = 1.0
        return float(p)

    def _compute_debt(self) -> None:
        """
        Calcula deuda simple y ponderada sobre el historial reciente.
        """
        cfg = self.config
        st = self.state

        if not self._proba_history:
            st.debt_simple = 0.0
            st.debt_weighted = 0.0
            st.n_strong_last = 0
            return

        probas = np.array(self._proba_history, dtype=float)

        # Tasa de deuda (exceso sobre base)
        rates = np.maximum(0.0, probas - cfg.p_base_debt)

        n = len(rates)
        if n == 1:
            debt_simple = float(rates[0])
            debt_weighted = float(rates[0])
        else:
            weights = np.linspace(0.6, 1.0, n)  # más peso a lo reciente
            debt_simple = float(np.sum(rates * weights))
            debt_weighted = float(debt_simple / np.sum(weights))

        st.debt_simple = debt_simple
        st.debt_weighted = debt_weighted

        # Contar ventanas "muy shock" en el historial
        strong_flags = np.array(self._strong_history, dtype=int)
        st.n_strong_last = int(np.sum(strong_flags))

    # ------------------------------------------------------------
    # UPDATE PRINCIPAL
    # ------------------------------------------------------------

    def update(
        self,
        segment,                      # np.ndarray, no se usa aquí, pero se mantiene por API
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
            - "ANALYSIS": única fase soportada por ahora.
            - En otras fases se devuelve el último estado.
        """
        cfg = self.config
        st = self.state

        if phase != "ANALYSIS":
            # No cambiamos nada en otras fases (por ahora)
            return st.to_dict()

        # Guardar probabilidades crudas
        st.last_p_rf = float(p_rf)
        st.last_p_xgb = float(p_xgb)
        st.last_p_cnn = float(p_cnn)

        # Ensemble lineal
        p_ens = self._fuse_proba(p_rf, p_xgb, p_cnn)
        st.last_p_ensemble = p_ens

        # Ventana shock (flag binario)
        is_shock_window = p_ens >= cfg.p_th
        st.window_shock = bool(is_shock_window)

        # Actualizar contadores
        st.n_windows += 1
        if is_shock_window:
            st.n_shock_windows += 1

        if st.n_windows > 0:
            st.shock_ratio = st.n_shock_windows / float(st.n_windows)
        else:
            st.shock_ratio = 0.0

        # Guardar en historial para deuda
        self._proba_history.append(p_ens)
        self._strong_history.append(1 if p_ens >= cfg.strong_p_th else 0)

        # Deuda
        self._compute_debt()

        # Decisión a nivel ventana (podrías mantener min_consecutive si quieres)
        st.window_decision = "SHOCK" if is_shock_window else "NO_SHOCK"

        # ------------------------------------
        # Árbol de decisión (Ruta A / Ruta B)
        # ------------------------------------
        decision = "NO_SHOCK"
        reason = "MONITORING"

        # Ruta A: ratio clásico
        if (
            st.n_windows >= cfg.min_windows_for_decision
            and st.shock_ratio >= cfg.shock_ratio_th
        ):
            decision = "SHOCK_ADVISED"
            reason = f"ROUTE_A_RATIO (ratio={st.shock_ratio:.2f} >= {cfg.shock_ratio_th:.2f})"

        # Ruta B: deuda (zona gris + deuda + evidencia fuerte mínima)
        elif (
            st.n_windows >= cfg.min_windows_for_decision
            and st.shock_ratio >= cfg.min_ratio_debt
            and st.debt_weighted >= cfg.thr_debt_avg
            and st.n_strong_last >= cfg.min_strong_last
        ):
            decision = "SHOCK_ADVISED"
            reason = (
                f"ROUTE_B_DEBT (ratio={st.shock_ratio:.2f}, "
                f"debt={st.debt_weighted:.3f}, strong_last={st.n_strong_last})"
            )

        st.decision = decision
        st.reason = reason

        return st.to_dict()