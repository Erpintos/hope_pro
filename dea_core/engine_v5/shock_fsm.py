# dea_core/engine_v5/shock_fsm.py

from dataclasses import dataclass


class ShockFSMState:
    MONITORING = "MONITORING"
    PRE_SHOCK = "PRE_SHOCK"
    SHOCK_LOCKED = "SHOCK_LOCKED"


@dataclass
class ShockFSMConfig:
    pre_shock_sec: float = 2.0    # tiempo mínimo de "evidencia" antes de bloquear shock
    release_sec: float = 3.0      # tiempo de señal limpia para soltar el shock
    ratio_release: float = 0.15   # ratio por debajo del cual consideramos "no-shock" fuerte


class ShockStateMachine:
    """
    Máquina de estados para estabilizar la decisión de shock.
    - MONITORING: sin evidencia suficiente.
    - PRE_SHOCK: hay evidencia, pero aún estamos confirmando.
    - SHOCK_LOCKED: decisión firme de shock (se ordena carga).
    """

    def __init__(self, config: ShockFSMConfig):
        self.config = config
        self.state = ShockFSMState.MONITORING
        self._pre_timer = 0.0
        self._release_timer = 0.0

    def reset(self) -> None:
        self.state = ShockFSMState.MONITORING
        self._pre_timer = 0.0
        self._release_timer = 0.0

    def update(self, shock_ratio: float, want_shock: bool, dt: float) -> str:
        """
        Actualiza la máquina de estados.

        shock_ratio : ratio de ventanas shock en la memoria
        want_shock  : True si la lógica de IA+Deuda pide SHOCK ahora mismo
        dt          : segundos desde la última actualización
        """
        dt = max(dt, 0.0)

        # Si estamos en estado LOCKED, aplicamos histéresis de salida
        if self.state == ShockFSMState.SHOCK_LOCKED:
            if shock_ratio <= self.config.ratio_release:
                self._release_timer += dt
                if self._release_timer >= self.config.release_sec:
                    # Señal limpia suficiente tiempo → soltamos
                    self.reset()
            else:
                # Sigue habiendo evidencia de shock, reseteamos release_timer
                self._release_timer = 0.0
            return self.state

        # No estamos en LOCKED → evaluar entrada a shock
        if want_shock:
            self._pre_timer += dt
            self._release_timer = 0.0

            if self._pre_timer >= self.config.pre_shock_sec:
                # Decisión firme
                self.state = ShockFSMState.SHOCK_LOCKED
            else:
                # Aún confirmando
                self.state = ShockFSMState.PRE_SHOCK
        else:
            # Sin evidencia consistente → volvemos a MONITOR
            self._pre_timer = 0.0
            self._release_timer = 0.0
            self.state = ShockFSMState.MONITORING

        return self.state