#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict
import math


@dataclass
class PintosConfig:
    """
    Configuración Maestra de Pintos_V7.
    Estrategia: Safety First (70% RF / 30% CNN).
    """
    # --- FUSIÓN HÍBRIDA ---
    alpha_rf: float = 0.70         # peso RF
    alpha_cnn: float = 0.30        # peso CNN
    cnn_veto_thresh: float = 0.15  # si CNN ve señal muy limpia, frena

    # --- VOTO PONDERADO ---
    p_min_for_vote: float = 0.35   # gate de entrada
    p_high_conf: float = 0.90      # modo turbo

    weight_normal: float = 1.0
    weight_turbo: float = 2.5      # aceleración cuando hay certeza

    # --- DISPARO (RATIO) ---
    ratio_shock_th: float = 0.40   # densidad mínima de evidencia

    # --- DEUDA (Rescate FV Fina) ---
    debt_start_ratio: float = 0.25
    debt_threshold: float = 0.70
    debt_gain: float = 0.12
    debt_accel_factor: float = 1.5

    # --- LIMPIEZA / OLVIDO ---
    debt_decay_normal: float = 0.95
    debt_decay_fast: float = 0.75
    p_clean_signal: float = 0.20   # señal “limpia” → borrado rápido

    # --- MEMORIA / TIEMPO ---
    fs: float = 250.0
    history_len: int = 12          # ~6 s si paso=0.5s
    min_stability: int = 8         # mínimo ~4s para aconsejar shock


class Pintos_V7:
    """
    Motor de decisión V7.

    Recibe probabilidades RF + CNN por ventana y aplica:
    - Fusión híbrida (alpha_rf / alpha_cnn)
    - Turbo por alta confianza
    - Ratio temporal de evidencia
    - Deuda para FV fina
    """

    def __init__(self, config: Optional[PintosConfig] = None):
        self.cfg = config or PintosConfig()
        self.reset()

    # --------------------------------------------------
    # API principal
    # --------------------------------------------------
    def reset(self) -> None:
        """Resetea memoria interna (para nuevo episodio)."""
        self.history: List[Dict] = []  # cada item: {"w":..., "is_shock":..., "p_ens":...}
        self.debt: float = 0.0
        self.last_decision: str = "NO_SHOCK"
        self.last_t: Optional[float] = None

    def step(self, t: float, p_rf: float, p_cnn: float) -> Dict:
        """
        Paso de decisión.

        Parameters
        ----------
        t     : instante central de la ventana (segundos)
        p_rf  : prob RF (0–1)
        p_cnn : prob CNN (0–1)

        Returns
        -------
        dict con:
            - t, p_rf, p_cnn, p_ens
            - ratio, debt
            - dec: "NO_SHOCK" | "SHOCK_ADVISED"
        """
        cfg = self.cfg

        # 1) Sanitizar entradas
        p_rf = float(min(max(p_rf, 0.0), 1.0))
        p_cnn = float(min(max(p_cnn, 0.0), 1.0))

        # 2) Fusión híbrida
        p_ens = cfg.alpha_rf * p_rf + cfg.alpha_cnn * p_cnn

        # 3) Peso turbo (ventanas muy claras)
        if p_ens >= cfg.p_high_conf:
            weight = cfg.weight_turbo
        else:
            weight = cfg.weight_normal

        # 4) CNN veto: si la CNN ve señal muy limpia y la prob global es baja,
        #    usamos limpieza rápida de deuda.
        cnn_says_clean = (p_cnn < cfg.cnn_veto_thresh)

        # 5) Actualizar historia y ratio
        #    - Solo consideramos “evidencia de shock” si p_ens >= p_min_for_vote
        if p_ens >= cfg.p_min_for_vote:
            is_shock = 1
        else:
            is_shock = 0

        self._append_history(p_ens, weight, is_shock)
        ratio = self._compute_ratio()

        # 6) Deuda: acumular si hay ratio medio-alto
        if ratio >= cfg.debt_start_ratio:
            # Gana deuda proporcional al ratio, con factor de aceleración
            self.debt += cfg.debt_gain * ratio * cfg.debt_accel_factor
        else:
            # Decaimiento de deuda según limpieza de señal
            if cnn_says_clean and p_ens < cfg.p_clean_signal:
                # Señal limpia → olvido rápido
                self.debt *= cfg.debt_decay_fast
            else:
                self.debt *= cfg.debt_decay_normal

        # Clamp de deuda [0,1.5] por seguridad numérica
        self.debt = max(0.0, min(self.debt, 1.5))

        # 7) Decisión final
        shock_by_ratio = (ratio >= cfg.ratio_shock_th)
        shock_by_debt = (self.debt >= cfg.debt_threshold)

        if (shock_by_ratio or shock_by_debt) and len(self.history) >= cfg.min_stability:
            decision = "SHOCK_ADVISED"
        else:
            decision = "NO_SHOCK"

        self.last_decision = decision
        self.last_t = t

        return {
            "t": t,
            "p_rf": p_rf,
            "p_cnn": p_cnn,
            "p_ens": p_ens,
            "ratio": ratio,
            "debt": self.debt,
            "dec": decision,
        }

    # --------------------------------------------------
    # Helpers internos
    # --------------------------------------------------
    def _append_history(self, p_ens: float, weight: float, is_shock: int) -> None:
        """Añade muestra a la historia circular."""
        self.history.append({
            "p_ens": float(p_ens),
            "w": float(weight),
            "is_shock": int(is_shock),
        })
        # Mantener longitud máxima
        if len(self.history) > self.cfg.history_len:
            self.history.pop(0)

    def _compute_ratio(self) -> float:
        """
        Calcula el ratio de evidencia de shock en la ventana deslizante.

        Implementación:
            ratio = sum(w_i * is_shock_i) / sum(w_i)

        donde is_shock_i = 1 si la ventana superó p_min_for_vote.
        """
        if not self.history:
            return 0.0

        num = 0.0
        den = 0.0
        for h in self.history:
            w = h["w"]
            den += w
            if h["is_shock"]:
                num += w

        if den <= 0.0:
            return 0.0

        return num / den