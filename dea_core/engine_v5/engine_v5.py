#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto


class FSMState(Enum):
    MONITORING = auto()
    SHOCK_LOCKED = auto()


class Decision(Enum):
    NO_SHOCK = "NO_SHOCK"
    SHOCK_ADVISED = "SHOCK_ADVISED"

@dataclass
class EngineParams:
    """
    Parámetros del Engine V5 (versión V6-safe).

    Sincronizado con RF V6 usando:
    - Umbral de ventana p_min_for_vote = 0.25
    - Modelo siempre en modo probabilístico (predict_proba), sin hard-threshold interno.
    """

    # --- VOTO PONDERADO ---
    # A partir de 0.25 ya dejamos votar a la ventana
    p_min_for_vote: float = 0.25      # por debajo de esto, no vota
    p_high_conf: float = 0.90         # alta certeza

    weight_normal: float = 1.0        # peso ventana normal
    weight_high: float = 2.0          # peso ventana alta certeza

    # --- RATIO / DEUDA (más conservador) ---
    ratio_shock_threshold: float = 0.55   # ratio ponderado exigente
    debt_start_ratio: float = 0.35        # a partir de aquí empieza a sumar deuda
    debt_threshold: float = 0.80          # deuda alta para disparar
    debt_gain: float = 0.10               # subida moderada de deuda
    debt_decay: float = 0.98              # decaimiento suave

    # --- MEMORIA / ESTABILIDAD ---
    history_len: int = 12                 # ~6 s si ventana=0.5 s
    min_windows_before_shock: int = 12    # mínimo de ventanas antes de poder chocar


@dataclass
class EngineV5Config:
    """
    Wrapper de compatibilidad para código antiguo.
    Internamente se mapea 1:1 a EngineParams.
    """
    p_min_for_vote: float = 0.25
    p_high_conf: float = 0.90
    weight_normal: float = 1.0
    weight_high: float = 2.0

    ratio_shock_threshold: float = 0.55
    debt_start_ratio: float = 0.35
    debt_threshold: float = 0.80
    debt_gain: float = 0.10
    debt_decay: float = 0.98

    history_len: int = 12
    min_windows_before_shock: int = 12
    
class PintosDEAEngineV5:
    """
    Engine V5 con voto ponderado + deuda.
    Esta versión está sincronizada con el RF V6 (umbral ~0.30).
    """

    def __init__(
        self,
        params: EngineParams | None = None,
        config: EngineV5Config | None = None,
    ):
        # Prioridad: params explícitos > config compatibilidad > defaults
        if params is not None:
            self.params = params
        elif config is not None:
            self.params = EngineParams(
                p_min_for_vote=config.p_min_for_vote,
                p_high_conf=config.p_high_conf,
                weight_normal=config.weight_normal,
                weight_high=config.weight_high,
                ratio_shock_threshold=config.ratio_shock_threshold,
                debt_start_ratio=config.debt_start_ratio,
                debt_threshold=config.debt_threshold,
                debt_gain=config.debt_gain,
                debt_decay=config.debt_decay,
                history_len=config.history_len,
                min_windows_before_shock=config.min_windows_before_shock,
            )
        else:
            self.params = EngineParams()

        # Estado interno
        self.fsm_state: FSMState = FSMState.MONITORING
        self.decision: Decision = Decision.NO_SHOCK

        # Acumuladores para voto ponderado
        self.total_weight: float = 0.0
        self.shock_weight: float = 0.0

        # Métricas expuestas
        self.ratio: float = 0.0
        self.debt: float = 0.0
        self.window_count: int = 0

    # -----------------------------
    # API PRINCIPAL
    # -----------------------------
    def step(self, t: float, p: float, cpr: int = 0):
        """
        t   -> tiempo (segundos) del centro de la ventana
        p   -> probabilidad RF/CNN de ritmo desfibrilable
        cpr -> 0/1 si hay RCP (por ahora solo se reporta)
        """

        # Si ya estamos lockeados en shock, mantenemos la decisión
        if self.fsm_state == FSMState.SHOCK_LOCKED:
            self.decision = Decision.SHOCK_ADVISED
            return {
                "t": t,
                "dec": self.decision.value,
                "fsm": self.fsm_state.name,
                "p": float(p),
                "ratio": float(self.ratio),
                "debt": float(self.debt),
                "cpr": int(cpr),
            }

        self.window_count += 1

        # 1) Actualizar ratio con voto ponderado
        self._update_weighted_ratio(p)

        # 2) Actualizar deuda
        self._update_debt()

        # 3) Tomar decisión final
        self._update_decision()

        return {
            "t": t,
            "dec": self.decision.value,
            "fsm": self.fsm_state.name,
            "p": float(p),
            "ratio": float(self.ratio),
            "debt": float(self.debt),
            "cpr": int(cpr),
        }

    # -----------------------------
    # LÓGICA INTERNA
    # -----------------------------
    def _update_weighted_ratio(self, p: float):
        """
        Voto ponderado:
        - p < p_min_for_vote      -> no vota
        - p_min_for_vote <= p < p_high_conf  -> voto normal
        - p >= p_high_conf        -> voto de alta certeza (más peso)
        """
        cfg = self.params

        if p < cfg.p_min_for_vote:
            weight = 0.0
            is_shock = 0.0
        elif p < cfg.p_high_conf:
            weight = cfg.weight_normal
            is_shock = 1.0
        else:
            weight = cfg.weight_high
            is_shock = 1.0

        if weight > 0.0:
            self.total_weight += weight
            self.shock_weight += weight * is_shock
            self.ratio = (
                self.shock_weight / self.total_weight if self.total_weight > 0 else 0.0
            )
        # Si no hay voto, ratio se mantiene

    def _update_debt(self):
        """
        Deuda basada en ratio:
        - Si ratio >= debt_start_ratio -> sube deuda
        - Si ratio  < debt_start_ratio -> decae deuda
        """
        cfg = self.params

        if self.ratio >= cfg.debt_start_ratio:
            delta = (self.ratio - cfg.debt_start_ratio) * cfg.debt_gain
            self.debt = min(1.0, self.debt + delta)
        else:
            self.debt *= cfg.debt_decay

    def _update_decision(self):
        """
        Criterio de shock:
        - Exigir nº mínimo de ventanas
        - Ratio ≥ ratio_shock_threshold
        - Deuda ≥ debt_threshold
        """
        cfg = self.params

        if self.window_count < cfg.min_windows_before_shock:
            self.decision = Decision.NO_SHOCK
            return

        if self.ratio >= cfg.ratio_shock_threshold and self.debt >= cfg.debt_threshold:
            self.decision = Decision.SHOCK_ADVISED
            self.fsm_state = FSMState.SHOCK_LOCKED
        else:
            self.decision = Decision.NO_SHOCK

    def reset(self):
        """
        Reinicia el motor para un nuevo episodio.
        """
        self.fsm_state = FSMState.MONITORING
        self.decision = Decision.NO_SHOCK
        self.total_weight = 0.0
        self.shock_weight = 0.0
        self.ratio = 0.0
        self.debt = 0.0
        self.window_count = 0


if __name__ == "__main__":
    # Test rápido: todas las ventanas p=0.9
    eng = PintosDEAEngineV5()
    win_len = 0.5
    for i in range(40):
        t = i * win_len
        out = eng.step(t, p=0.9, cpr=0)
        print(
            f"t={out['t']:6.2f}s  dec={out['dec']:12s}  "
            f"fsm={out['fsm']:13s}  p={out['p']:.3f}  "
            f"ratio={out['ratio']:.3f}  debt={out['debt']:.3f}"
        )
        if out["dec"] == "SHOCK_ADVISED":
            break
