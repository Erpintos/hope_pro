#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .rules import pintos_v8_decision, V8Inputs, V8Decision

class PintosV8ProductionEngine:
    """
    CLASE FINAL PARA PRODUCCIÓN (MERCADO).
    
    Esta clase añade la capa de MEMORIA TEMPORAL (Persistencia)
    sobre las reglas V8.
    
    Lógica:
    - Analiza ventana a ventana usando V8 Rules.
    - Mantiene un contador interno de persistencia.
    - Solo autoriza la descarga si V8 detecta SHOCK en 5 ventanas consecutivas
      (aprox 10-12 segundos de confirmación continua).
    """

    def __init__(self, required_windows: int = 5):
        self.required_windows = required_windows
        self.consecutive_shocks = 0
        self.shock_confirmed = False
        self.last_debug_info = {}

    def reset(self):
        """Reinicia el contador (ej. tras dar una descarga o cambio de paciente)."""
        self.consecutive_shocks = 0
        self.shock_confirmed = False

    def process_window(self, inputs: V8Inputs) -> str:
        """
        Procesa una nueva ventana de datos en tiempo real.
        
        Retorna:
            "SHOCK_ADVISED" -> ¡CARGAR Y DISPARAR! (Confirmado 5 veces)
            "ANALYZING"     -> Detectando posible shock, pero verificando...
            "NO_SHOCK"      -> Ritmo seguro o ruido.
        """
        
        # 1. Consultar al Oráculo (Reglas V8)
        raw_decision, debug = pintos_v8_decision(inputs)
        self.last_debug_info = debug

        # 2. Lógica de Persistencia (La regla de oro)
        if raw_decision.value == "SHOCK": # Aseguramos comparar el valor o el Enum
            self.consecutive_shocks += 1
        else:
            # Si una sola ventana dice NO, el contador se rompe.
            self.consecutive_shocks = 0
            self.shock_confirmed = False

        # 3. Decisión Final de Producción
        if self.consecutive_shocks >= self.required_windows:
            self.shock_confirmed = True
            return "SHOCK_ADVISED"  # <--- SEÑAL DE FUEGO
        
        elif self.consecutive_shocks > 0:
            return "ANALYZING"      # <--- Acumulando evidencia
            
        else:
            return "NO_SHOCK"

    def get_status(self):
        """Devuelve info de depuración."""
        return {
            "consecutive_count": self.consecutive_shocks,
            "shock_confirmed": self.shock_confirmed,
            "last_rule_debug": self.last_debug_info
        }