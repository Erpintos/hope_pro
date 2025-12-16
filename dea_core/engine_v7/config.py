#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass

@dataclass
class PintosConfig:
    """
    Configuración Maestra de Pintos_V7 (GOLDEN MASTER).
    Estrategia: Safety First (70% RF / 30% CNN).
    """

    # --- FUSIÓN HÍBRIDA (RF + CNN) ---
    alpha_rf: float = 0.70         # Peso RF (caja blanca)
    alpha_cnn: float = 0.30        # Peso CNN (caja negra)

    # --- FRENADO DE EMERGENCIA (CONFLICTO EXTREMO) ---
    # Si un modelo está muy seguro de NO_SHOCK (< p_low_conflict)
    # y el otro muy seguro de SHOCK (> p_high_conflict),
    # aplicamos un frenazo fuerte a ambos (× conflict_brake_factor).
    p_low_conflict: float = 0.20
    p_high_conflict: float = 0.80
    conflict_brake_factor: float = 0.30

    # --- VETO / LIMPIEZA GLOBAL ---
    # p_clean_signal se usa para decidir si la señal es "limpia" al
    # calcular la deuda (para aplicar decay rápido).
    p_clean_signal: float = 0.20

    # --- VOTO PONDERADO (Sliding Window de evidencia) ---
    p_min_for_vote: float = 0.35   # Mínimo para empezar a sumar votos
    p_high_conf: float = 0.90      # Zona de máxima confianza (Turbo)
    weight_normal: float = 1.0
    weight_turbo: float = 2.0

    # --- DISPARO (Ratio temporal) ---
    ratio_shock_th: float = 0.40   # Densidad mínima de evidencia

    # --- DEUDA (acumula "sospecha" para FV fina) ---
    debt_start_ratio: float = 0.25
    debt_threshold: float = 0.70
    debt_gain: float = 0.12
    debt_accel_factor: float = 1.5

    # --- LIMPIEZA DE DEUDA ---
    debt_decay_normal: float = 0.95
    debt_decay_fast: float = 0.70  # Borrado rápido si señal muy limpia

    # --- SUAVIZADO DEL RATIO ---
    smoothing_alpha: float = 0.5   # 0 = muy lento, 1 = muy rápido

    # --- MEMORIA ---
    fs: float = 250.0
    history_len: int = 12          # ~6 s si paso=0.5s
    min_stability: int = 6         # ~3 s de estabilidad mínima

    # --- DEBUG ---
    debug: bool = False