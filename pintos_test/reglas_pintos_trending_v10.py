# =============================================================================
# PINTOS TRENDING V10 – TREND ENGINE + 5 RULES + CONFIDENCE SCORING
# =============================================================================
import numpy as np
from collections import deque


# =============================================================================
# Trending Memory (últimas N ventanas)
# =============================================================================
class TrendingMemory:
    def __init__(self, max_windows=6):
        self.max_windows = max_windows
        self.history = {
            "lpm": deque(maxlen=max_windows),
            "df_hz": deque(maxlen=max_windows),
            "sqi": deque(maxlen=max_windows),
            "noise": deque(maxlen=max_windows),
            "amp": deque(maxlen=max_windows),
            "decision": deque(maxlen=max_windows),   # motor: SHOCK / NO_SHOCK
        }

    def update(self, metrics: dict):
        """ metrics = {
              lpm, df_hz, sqi_total, noise_index, amp_ptp_mv, decision
            }
        """
        self.history["lpm"].append(metrics["lpm"])
        self.history["df_hz"].append(metrics["df_hz"])
        self.history["sqi"].append(metrics["sqi_total"])
        self.history["noise"].append(metrics["noise_index"])
        self.history["amp"].append(metrics["amp_ptp_mv"])
        self.history["decision"].append(metrics["decision"])

    def ready(self):
        return len(self.history["lpm"]) >= 3


# =============================================================================
# Helpers
# =============================================================================

def rel_change(a, b):
    """Cambio relativo |b - a| / max(a, 1)."""
    return abs(b - a) / max(abs(a), 1e-6)


def slope(values):
    """Pendiente simple (tendencia)."""
    if len(values) < 3:
        return 0.0
    x = np.arange(len(values))
    y = np.array(values)
    m, _ = np.polyfit(x, y, 1)
    return float(m)


# =============================================================================
# 5 REGLAS
# =============================================================================

def rule_quality(sqi, noise):
    """Regla 5: Calidad."""
    # SQI_total 0–1, noise_index 0–100
    if sqi < 0.3:
        return 0.0
    if sqi > 0.85 and noise < 20:
        return 1.0
    return float(max(0.0, min(1.0, sqi - noise * 0.005)))


def rule_coherence(lpm_hist, df_hist):
    """Regla 1: Coherencia LPM–DF."""
    if len(lpm_hist) < 2:
        return 0.5

    last_lpm = lpm_hist[-1]
    last_df = df_hist[-1]

    # Frecuencia DF estimada en LPM
    df_lpm = last_df * 60.0
    delta = abs(df_lpm - last_lpm)

    if delta < 20:
        return 1.0
    if delta > 80:
        return 0.0
    return float(max(0.0, 1.0 - delta / 80.0))


def rule_persistence(decision_hist):
    """Regla 2: Persistencia del ritmo."""
    if len(decision_hist) < 3:
        return 0.3  

    last3 = decision_hist[-3:]
    if all(d == "SHOCK" for d in last3):
        return 1.0
    if len(set(last3)) == 1:
        return 0.6  
    return 0.2  


def rule_fisiologia(lpm_hist):
    """Regla 3: Plausibilidad fisiológica."""
    if len(lpm_hist) < 2:
        return 0.5

    prev = lpm_hist[-2]
    curr = lpm_hist[-1]

    rc = rel_change(prev, curr)

    if rc < 0.25:
        return 1.0
    if rc > 1.0:
        return 0.0

    return float(max(0.0, 1.0 - rc))


def rule_trend_amp(amp_hist):
    """Regla 4: Dirección de la tendencia (amplitud)."""
    m = slope(amp_hist)

    # Caída rápida → deterioro → aumenta confianza shock
    if m < -0.1:
        return 1.0
    # Caída suave
    if m < -0.03:
        return 0.7
    # Estable
    if abs(m) < 0.02:
        return 0.5
    # Subida → recuperación
    if m > 0.05:
        return 0.2
    return 0.4


# =============================================================================
# SCORE FINAL
# =============================================================================

def compute_decision_confidence(mem: TrendingMemory):
    if not mem.ready():
        return 0.3

    h = mem.history

    quality_score = rule_quality(h["sqi"][-1], h["noise"][-1])
    coherence_score = rule_coherence(h["lpm"], h["df_hz"])
    persistence_score = rule_persistence(h["decision"])
    physio_score = rule_fisiologia(h["lpm"])
    trend_score = rule_trend_amp(h["amp"])

    final = (
        0.4 * quality_score +
        0.2 * coherence_score +
        0.2 * persistence_score +
        0.1 * physio_score +
        0.1 * trend_score
    )

    return float(max(0.0, min(1.0, final)))


# =============================================================================
# DECISIÓN FINAL
# =============================================================================

def trending_decision(raw_decision: str, confidence: float):
    """
    raw_decision = salida del motor físico: "SHOCK" o "NO_SHOCK"
    confidence = 0–1 del trending.
    """
    if confidence >= 0.8:
        return raw_decision, "HIGH_CONFIDENCE"

    if 0.5 <= confidence < 0.8:
        return raw_decision, "RECHECK_NEXT_WINDOW"

    return "NO_SHOCK", "LOW_CONFIDENCE"