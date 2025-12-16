#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Any
import statistics  # 👈 NUEVO

from .config import PintosConfig


@dataclass
class Pintos_V7:
    """
    Pintos Engine V7 (motor lógico).
    - Recibe p_rf y p_cnn ventana a ventana.
    - Aplica:
        * Fusión híbrida RF+CNN.
        * Frenazo asimétrico por discrepancia fuerte RF/CNN.
        * Voto ponderado en ventana deslizante (solo altos cuentan).
        * Deuda para FV fina.
        * Protección frente a 0.5 sostenido (stale en zona neutra).
        * Disparo con SHOCK_LOCKED.
    """
    cfg: PintosConfig = field(default_factory=PintosConfig)

    # Estado interno
    ratio: float = 0.0
    debt: float = 0.0
    locked: bool = False
    count: int = 0

    score_hist: Deque[float] = field(default_factory=deque)
    weight_hist: Deque[float] = field(default_factory=deque)
    p_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=10))  # historial p_ens

    last_t: float = 0.0
    last_stale: bool = False

    def reset(self) -> None:
        """Reinicio duro del motor (nuevo paciente / post descarga)."""
        self.ratio = 0.0
        self.debt = 0.0
        self.locked = False
        self.count = 0
        self.score_hist.clear()
        self.weight_hist.clear()
        self.p_hist.clear()
        self.last_t = 0.0
        self.last_stale = False

    # -----------------------------------------------------
    # Paso principal
    # -----------------------------------------------------
    def step(self, t_now: float, p_rf: float, p_cnn: float) -> Dict[str, Any]:
        """
        Paso del motor:
        - t_now: tiempo (s) del centro de la ventana.
        - p_rf, p_cnn: probabilidades instantáneas de SHOCK de RF y CNN.
        Devuelve un dict con:
           decision: "NO_SHOCK" | "SHOCK_ADVISED"
           ratio   : ratio suavizado de votos positivos
           debt    : deuda acumulada
           p_ens   : probabilidad fusionada final (post-frenazo)
        """
        self.last_t = t_now
        dec, ratio, debt, p_ens = self._update(p_rf, p_cnn)

        out = {
            "decision": dec,
            "ratio": round(ratio, 3),
            "debt": round(debt, 3),
            "p_ens": round(p_ens, 3),
        }

        if self.cfg.debug:
            out["raw_count"] = self.count
            out["stale"] = self.last_stale

        return out

    # -----------------------------------------------------
    # Núcleo de lógica
    # -----------------------------------------------------
    def _update(self, p_rf: float, p_cnn: float):
        cfg = self.cfg

        if self.locked:
            # Una vez dispara, permanece en SHOCK_ADVISED
            return "SHOCK_ADVISED", self.ratio, self.debt, self._fuse_prob(p_rf, p_cnn)

        self.count += 1

        # --- 1) FUSIÓN + FRENADO ASIMÉTRICO POR DISCREPANCIA ---

        # Mezcla original (sin frenos) para diagnóstico / limpieza de deuda
        p_ens_orig = self._fuse_prob(p_rf, p_cnn)

        # Frenazo asimétrico HybridEngine (RF <-> CNN)
        p_rf_eff, p_cnn_eff = self._apply_discrepancy_brake(p_rf, p_cnn)

        # Probabilidad efectivamente usada por el motor (tras frenazo)
        p_ens = self._fuse_prob(p_rf_eff, p_cnn_eff)

        # Registrar histórico de p_ens para detección de stale (0.5 sostenido)
        self.p_hist.append(p_ens)
        stale = self._detect_stale()
        self.last_stale = stale

        # --- 2) ZONA ALTA / NEUTRA / BAJA ---

        if p_ens >= 0.60:
            zone_high = True
        else:
            zone_high = False

        # --- 3) VOTO PONDERADO (ventana deslizante) ---

        # Por defecto voto "negativo" (no shock)
        w = 0.5
        s = 0.0

        # Solo la zona ALTA cuenta como evidencia de shock
        if zone_high and p_ens >= cfg.p_high_conf:
            # Zona de máxima confianza → turbo
            w = cfg.weight_turbo
            s = cfg.weight_turbo
        elif zone_high and p_ens >= cfg.p_min_for_vote:
            # Zona alta útil → voto normal
            w = cfg.weight_normal
            s = cfg.weight_normal

        # Si stale=True → no añadimos voto positivo
        if stale:
            s = 0.0
            w = cfg.weight_normal

        self.score_hist.append(s)
        self.weight_hist.append(w)

        # Limitar longitud de memoria
        while len(self.score_hist) > cfg.history_len:
            self.score_hist.popleft()
        while len(self.weight_hist) > cfg.history_len:
            self.weight_hist.popleft()

        tot_w = sum(self.weight_hist)
        raw_ratio = (sum(self.score_hist) / tot_w) if tot_w > 0 else 0.0

        # Suavizado exponencial del ratio
        a = cfg.smoothing_alpha
        self.ratio = a * raw_ratio + (1.0 - a) * self.ratio

        # --- 4) DEUDA ---

        if stale:
            # Episodio "plano" en zona neutra → nunca subir deuda, solo limpiar
            if p_ens_orig < cfg.p_clean_signal:
                decay = cfg.debt_decay_fast
            else:
                decay = cfg.debt_decay_normal
            self.debt *= decay
        else:
            # Lógica V7 clásica, pero alimentada por ratio nuevo
            if self.ratio >= cfg.debt_start_ratio:
                # Acumulamos deuda si el ratio está ya por encima del umbral de inicio
                gain = cfg.debt_gain
                if self.ratio > 0.5:
                    gain *= cfg.debt_accel_factor
                self.debt = min(1.0, self.debt + (self.ratio - cfg.debt_start_ratio) * gain)
            else:
                # Si la mezcla ORIGINAL (sin frenos) es muy limpia, borramos deuda agresivo
                if p_ens_orig < cfg.p_clean_signal:
                    decay = cfg.debt_decay_fast
                else:
                    decay = cfg.debt_decay_normal
                self.debt *= decay

        # --- 5) DECISIÓN ---

        dec = "NO_SHOCK"
        if self.count >= cfg.min_stability and not stale:
            if self.ratio >= cfg.ratio_shock_th or self.debt >= cfg.debt_threshold:
                dec = "SHOCK_ADVISED"
                self.locked = True

        return dec, self.ratio, self.debt, p_ens

    # -----------------------------------------------------
    # Utilidades internas
    # -----------------------------------------------------
    def _fuse_prob(self, p_rf: float, p_cnn: float) -> float:
        """Mezcla RF + CNN según pesos alpha."""
        return (self.cfg.alpha_rf * p_rf) + (self.cfg.alpha_cnn * p_cnn)

    def _apply_discrepancy_brake(self, p_rf: float, p_cnn: float):
        """
        Frenazo asimétrico (HybridEngine):
        - RF bajo / CNN muy alta → castigamos fuerte a CNN (bigeminismo).
        - RF alto / CNN muy baja → frenazo suave a RF (ruido / artefactos).
        - Sin discrepancia fuerte → no tocamos nada.
        """
        p_rf_eff = p_rf
        p_cnn_eff = p_cnn

        p_hi = max(p_rf, p_cnn)
        p_lo = min(p_rf, p_cnn)
        diff = p_hi - p_lo

        # discrepancia fuerte
        if diff >= 0.60 and p_hi >= 0.60:
            # CNN flipada (RF tranquilo)
            if p_cnn > p_rf:
                gamma_cnn = 0.5  # frenazo fuerte a CNN
                p_cnn_eff = p_rf + gamma_cnn * (p_cnn - p_rf)
                p_rf_eff = p_rf
            # RF nervioso (ruido/energía)
            elif p_rf > p_cnn:
                gamma_rf = 0.7   # frenazo suave a RF
                p_rf_eff = p_cnn + gamma_rf * (p_rf - p_cnn)
                p_cnn_eff = p_cnn

        # clamp
        p_rf_eff = max(0.0, min(1.0, p_rf_eff))
        p_cnn_eff = max(0.0, min(1.0, p_cnn_eff))
        return p_rf_eff, p_cnn_eff

    def _detect_stale(self) -> bool:
        """
        Detecta 'stale data':
        - varianza muy baja en las últimas N p_ens
        - media en zona neutra (0.45–0.55)
        → caso típico: p_ens = 0.5 constante.
        """
        if len(self.p_hist) < self.p_hist.maxlen:
            return False

        var_hist = statistics.pvariance(self.p_hist)
        mean_hist = statistics.mean(self.p_hist)

        if var_hist < 0.001 and 0.45 <= mean_hist <= 0.55:
            return True
        return False
