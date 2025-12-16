# dea_core/aed_protocol_manager.py
"""
Jefe de protocolo del DEA.

Gestiona el ciclo de alto nivel:
    ANALYZING -> CHARGING -> SHOCK_DELIVERED -> CPR_PAUSE -> ANALYZING

El Engine V5 solo detecta ritmos. El AEDProtocolManager decide
cuándo analizar, cuándo cargar, cuándo descargar y cuándo resetear.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class AEDConfig:
    """Parámetros de protocolo (puedes ajustarlos luego)."""
    cpr_time_sec: int = 120           # Duración de RCP entre análisis
    auto_reconfirm: bool = False      # Si quieres re-analizar justo antes del shock


class AEDProtocolManager:
    """
    Controlador de alto nivel del DEA.

    Estados:
        - ANALYZING: el engine trabaja y decide shock/no shock.
        - CHARGING: se está cargando el condensador.
        - CPR_PAUSE: fase de RCP, el engine está "dormido".

    El propio hardware (fuera de aquí) decide exactamente cuándo
    está listo para descargar y ejecuta el shock físico.
    """

    def __init__(self, engine, config: AEDConfig | None = None):
        self.engine = engine
        self.config = config or AEDConfig()

        self.state: str = "ANALYZING"
        self.cpr_timer: int = 0

        # Último resultado bruto del engine (para logs)
        self.last_engine_result: dict | None = None

    # ----------------------------------------------------------
    # API principal: se llama por ventana
    # ----------------------------------------------------------
    def process_window(self, t: float, p_shock: float, impedancia: float = 0.0) -> str:
        """
        Procesa una ventana de análisis desde la app/simulador.

        Devuelve un mensaje de texto tipo:
            "AUDIO: ANALYZING..."
            "AUDIO: SHOCK ADVISED. CHARGING..."
            "AUDIO: SHOCK DELIVERED. START CPR."
            "AUDIO: PUSH HARDER..."
        """

        # ESTADO 1: ANALIZANDO
        if self.state == "ANALYZING":
            # El engine trabaja aquí
            self.last_engine_result = self.engine.step(t, p_shock)

            if self.last_engine_result["dec"] == "SHOCK_ADVISED":
                # Pasamos a CHARGING, aquí ya no cambiamos de opinión
                self.state = "CHARGING"
                return "AUDIO: SHOCK ADVISED. CHARGING..."
            else:
                return "AUDIO: ANALYZING..."

        # ESTADO 2: CARGANDO
        elif self.state == "CHARGING":
            # En un DEA real aquí esperarías a:
            #   - energía OK
            #   - botón pulsado
            # En simulación simplificamos: siempre listo.
            ready_to_shock = self._hardware_charge_sim()

            if self.config.auto_reconfirm:
                # Opcional: una última mirada justo antes del shock
                self.last_engine_result = self.engine.step(t, p_shock)

            if ready_to_shock:
                # El hardware aplica el shock físico
                self._deliver_shock()

                # REGLA CRÍTICA: BORRÓN Y CUENTA NUEVA
                self.engine.reset()

                # Entramos en fase de RCP
                self.state = "CPR_PAUSE"
                self.cpr_timer = self.config.cpr_time_sec

                return "AUDIO: SHOCK DELIVERED. START CPR."

            return "AUDIO: CHARGING..."

        # ESTADO 3: RCP
        elif self.state == "CPR_PAUSE":
            # Aquí el engine NO se usa, solo contamos tiempo
            self.cpr_timer -= 1

            if self.cpr_timer <= 0:
                # Se acabó la RCP → nuevo análisis limpio
                self.engine.reset()
                self.state = "ANALYZING"
                return "AUDIO: STOP CPR. DO NOT TOUCH PATIENT. ANALYZING..."

            return "AUDIO: PUSH HARDER..."

        # Fallback (no debería ocurrir)
        else:
            self.state = "ANALYZING"
            self.engine.reset()
            return "AUDIO: ANALYZING..."

    # ----------------------------------------------------------
    # Métodos internos (simulados aquí, reales en hardware)
    # ----------------------------------------------------------
    def _hardware_charge_sim(self) -> bool:
        """
        Simulación simplificada de carga de condensador.
        En hardware real, esto consulta al módulo de potencia.
        """
        return True

    def _deliver_shock(self) -> None:
        """
        Punto de integración con hardware de descarga.
        Aquí solo dejamos el hook.
        """
        # Ejemplo: registrar en logs, telemetría, etc.
        pass

    # ----------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------
    def reset_protocol(self) -> None:
        """
        Reset completo del protocolo + engine.
        Útil si el usuario apaga o reinicia el dispositivo.
        """
        self.engine.reset()
        self.state = "ANALYZING"
        self.cpr_timer = 0
        self.last_engine_result = None