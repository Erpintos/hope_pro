# dea_core/engine_v6.py

from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from enum import Enum, auto


class FSMState(Enum):
    MONITORING = auto()
    SHOCK_LOCKED = auto()


class Decision(Enum):
    NO_SHOCK = "NO_SHOCK"
    SHOCK_ADVISED = "SHOCK_ADVISED"


@dataclass
class EngineV6Config:
    """
    Configuración del Engine V6:
    - Voto ponderado (p_min, high_conf, pesos)
    - Ventana deslizante (historia finita)
    - Ratio suavizado
    - Deuda con aceleración y olvido rápido
    """
    # Voto ponderado
    p_min_vote: float = 0.40
    p_high_conf: float = 0.90
    weight_normal: float = 1.0
    weight_high: float = 2.5

    # Ratio y disparo
    shock_ratio_th: float = 0.32
    smoothing_alpha: float = 0.3

    # Deuda
    debt_start_ratio: float = 0.20
    debt_threshold: float = 0.65
    debt_gain_base: float = 0.12
    debt_accel_factor: float = 2.0

    # Olvido de deuda
    debt_decay_normal: float = 0.95
    debt_decay_fast: float = 0.75
    p_clean_signal: float = 0.20

    # Memoria
    history_len: int = 12      # ~6 s si win=0.5 s
    min_stability: int = 5     # mín. ventanas antes de disparar


class PintosDEAEngineV6:
    """
    Engine V6:
    - Entrada: p_shock (ya fusionado RF+XGB+CNN, cuando lo tengamos).
    - Lógica: voto ponderado + ventana deslizante + ratio suavizado + deuda.
    - Salida: SHOCK / NO_SHOCK + ratio + deuda.
    """

    def __init__(self, fs: float = 250.0, config: EngineV6Config | None = None):
        self.fs = fs
        self.config = config or EngineV6Config()

        self.fsm_state: FSMState = FSMState.MONITORING
        self.decision: Decision = Decision.NO_SHOCK

        self.score_history = deque(maxlen=self.config.history_len)
        self.weight_history = deque(maxlen=self.config.history_len)

        self.ratio_smoothed: float = 0.0
        self.debt: float = 0.0
        self.window_count: int = 0

    # -----------------------------
    # API pública
    # -----------------------------
    def reset(self):
        self.fsm_state = FSMState.MONITORING
        self.decision = Decision.NO_SHOCK
        self.score_history.clear()
        self.weight_history.clear()
        self.ratio_smoothed = 0.0
        self.debt = 0.0
        self.window_count = 0

    def step(self, t: float, p_shock: float, cpr: int = 0) -> dict:
        """
        t: tiempo (s) centro de ventana
        p_shock: probabilidad desfibrilable [0,1]
        cpr: 0/1 si hay RCP (de momento solo se loguea)
        """
        cfg = self.config

        if self.fsm_state == FSMState.SHOCK_LOCKED:
            self.decision = Decision.SHOCK_ADVISED
            return self._build_output(t, p_shock, cpr)

        self.window_count += 1

        # 1) Voto ponderado
        w_i, score_i = self._compute_vote(p_shock)
        self.score_history.append(score_i)
        self.weight_history.append(w_i)

        # 2) Ratio en ventana deslizante
        total_score = sum(self.score_history)
        total_weight = sum(self.weight_history)
        raw_ratio = (total_score / total_weight) if total_weight > 0 else 0.0

        # 3) Suavizado exponencial
        alpha = cfg.smoothing_alpha
        self.ratio_smoothed = alpha * raw_ratio + (1 - alpha) * self.ratio_smoothed

        # 4) Deuda con aceleración y olvido
        self._update_debt(p_shock)

        # 5) Decisión final
        self._update_decision()

        return self._build_output(t, p_shock, cpr)

    # -----------------------------
    # Internos
    # -----------------------------
    def _compute_vote(self, p: float) -> tuple[float, float]:
        """
        Devuelve (peso, score_ponderado) para esta ventana.
        """
        cfg = self.config

        if p >= cfg.p_high_conf:
            w = cfg.weight_high
            score = 1.0 * w
        elif p >= cfg.p_min_vote:
            w = cfg.weight_normal
            score = 1.0 * w
        else:
            # el "no" también pesa: diluye el ratio
            w = 0.5
            score = 0.0

        return float(w), float(score)

    def _update_debt(self, p: float):
        cfg = self.config

        if self.ratio_smoothed >= cfg.debt_start_ratio:
            gain = cfg.debt_gain_base
            if self.ratio_smoothed > 0.5:
                gain *= 1.0 + (self.ratio_smoothed - 0.5) * cfg.debt_accel_factor

            delta = (self.ratio_smoothed - cfg.debt_start_ratio) * gain
            self.debt = min(1.0, self.debt + delta)
        else:
            # Si además la señal parece limpia (p muy bajo), olvidamos más rápido
            decay = cfg.debt_decay_fast if p < cfg.p_clean_signal else cfg.debt_decay_normal
            self.debt *= decay

    def _update_decision(self):
        cfg = self.config
        self.decision = Decision.NO_SHOCK

        if self.window_count < cfg.min_stability:
            return

        if self.ratio_smoothed >= cfg.shock_ratio_th:
            self.decision = Decision.SHOCK_ADVISED
            self.fsm_state = FSMState.SHOCK_LOCKED
        elif self.debt >= cfg.debt_threshold:
            self.decision = Decision.SHOCK_ADVISED
            self.fsm_state = FSMState.SHOCK_LOCKED

    def _build_output(self, t: float, p: float, cpr: int) -> dict:
        return {
            "t": float(t),
            "dec": self.decision.value,
            "fsm": self.fsm_state.name,
            "p": float(p),
            "ratio": float(self.ratio_smoothed),
            "debt": float(self.debt),
            "cpr": int(cpr),
        }


if __name__ == "__main__":
    # Test rápido
    eng = PintosDEAEngineV6()
    fs_win = 0.5
    for i in range(100):
        t = i * fs_win
        p = 0.92  # FV clara de prueba
        out = eng.step(t, p, cpr=0)
        print(
            f"t={out['t']:6.2f}s  dec={out['dec']:12s}  "
            f"fsm={out['fsm']:13s}  p={out['p']:.3f}  "
            f"ratio={out['ratio']:.3f}  debt={out['debt']:.3f}"
        )
        if out["dec"] == "SHOCK_ADVISED":
            break