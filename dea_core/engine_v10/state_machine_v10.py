# ==============================================================================
# 9. MÁQUINA DE ESTADOS V10 (STATE MACHINE)
# ==============================================================================
from enum import Enum, auto
from typing import Dict, Any, Tuple

class V10State(Enum):
    IDLE = auto()           # Esperando electrodos / inicio
    ANALYZING = auto()      # Buffer lleno, corriendo algoritmo
    CHARGING = auto()       # Decisión SHOCK, cargando condensador
    READY_TO_SHOCK = auto() # Carga completa, esperando botón
    SHOCK_DELIVERED = auto()# Descarga entregada
    CPR_COACH = auto()      # Metrónomo 100-120 bpm
    MONITORING = auto()     # No shock, vigilando cambios

def v10_step(
    current_state: V10State,
    brain_result: Dict[str, Any],
    timer_sec: float,
    button_pressed: bool = False,
    pads_ok: bool = True
) -> Tuple[V10State, str]:
    """
    Función de transición de estados del DEA.
    
    Args:
        current_state: Estado actual.
        brain_result: Dict que devuelve brain_rules_v10().
        timer_sec: Tiempo transcurrido en el estado actual.
        button_pressed: Si el usuario pulsó el botón de choque.
        pads_ok: Si los electrodos hacen buen contacto.
        
    Returns:
        (next_state, ui_message)
    """
    next_state = current_state
    ui_msg = ""

    # 1. Seguridad Global: Si se sueltan los parches, volver a IDLE/CHECK PADS
    if not pads_ok:
        return V10State.IDLE, "CONECTE ELECTRODOS"

    # 2. Lógica de Transición
    if current_state == V10State.IDLE:
        if pads_ok:
            next_state = V10State.ANALYZING
            ui_msg = "ANALIZANDO RITMO..."
        else:
            ui_msg = "CONECTE ELECTRODOS"

    elif current_state == V10State.ANALYZING:
        # El cerebro ya corrió fuera de esta función. Miramos la decisión.
        decision = brain_result.get("decision", "NO_SHOCK")
        
        if decision in ["SHOCK_ADVISED", "SHOCK_CONSIDER"]:
            next_state = V10State.CHARGING
            ui_msg = "CARGANDO..."
        elif decision == "CPR_ALERT":
            next_state = V10State.CPR_COACH
            ui_msg = "INICIE RCP AHORA"
        else:
            # NO_SHOCK o MONITOR
            next_state = V10State.MONITORING
            ui_msg = "NO TOQUE AL PACIENTE"

    elif current_state == V10State.CHARGING:
        # Simulamos carga (en hardware real esto depende del voltaje del condensador)
        if timer_sec > 3.0: # Simula 3 seg de carga
            next_state = V10State.READY_TO_SHOCK
            ui_msg = "PULSE BOTÓN PARPADEANTE"
        else:
            ui_msg = "CARGANDO..."

    elif current_state == V10State.READY_TO_SHOCK:
        if button_pressed:
            next_state = V10State.SHOCK_DELIVERED
            ui_msg = "DESCARGA ENVIADA"
        elif timer_sec > 30.0: # Timeout de seguridad (no pulsó)
            next_state = V10State.MONITORING 
            ui_msg = "TIEMPO AGOTADO - NO DESCARGA"
        else:
            ui_msg = "!!! PULSE BOTÓN !!!"

    elif current_state == V10State.SHOCK_DELIVERED:
        # Tras choque, siempre RCP
        next_state = V10State.CPR_COACH
        ui_msg = "INICIE RCP"

    elif current_state == V10State.MONITORING:
        # Si el cerebro cambia de opinión drásticamente (ej. entra en FV)
        if brain_result.get("decision") == "SHOCK_ADVISED":
            next_state = V10State.ANALYZING # Re-confirmar
        
        if timer_sec > 120.0: # 2 min de monitorización -> Check periódico
            next_state = V10State.ANALYZING
        else:
            ui_msg = "MONITORIZANDO - RITMO SEGURO"

    elif current_state == V10State.CPR_COACH:
        if timer_sec > 120.0: # 2 minutos de RCP estándar
            next_state = V10State.ANALYZING
            ui_msg = "DETENGA RCP - ANALIZANDO"
        else:
            ui_msg = "COMPRIMA FUERTE Y RÁPIDO"

    return next_state, ui_msg