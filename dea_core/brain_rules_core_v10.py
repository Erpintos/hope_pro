# dea_core/brain_rules_core_v10.py
from __future__ import annotations
import time
from typing import Dict, Any, Optional

import numpy as np

from dea_core.brain_metrics_v10 import compute_brain_metrics_v10

# ============================================================
# CONSTANTES
# ============================================================
REFRACTORY_PERIOD_SEC = 120.0

SHOCK_DECISION_THRESHOLD = 0.70   # corte básico IA
HIGH_RISK_THRESHOLD = 0.85        # riesgo muy alto


def brain_rules_core_v10(
    ecg_window: np.ndarray,
    fs: float,
    brain_raw: Dict[str, Any],
    time_since_last_shock: float = 999.0,
    rr_intervals_ms: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Adaptador unificado para el Core V10:
    - Calcula métricas cerebrales v10
    - Fusiona con IA (RF+CNN)
    - Aplica reglas clínicas
    - Devuelve decisión + scores + métricas
    """

    # --------------------------------------------------------
    # 1) MÉTRICAS CEREBRALES V10
    # --------------------------------------------------------
    metrics = compute_brain_metrics_v10(
        w=ecg_window,
        fs=fs,
        rr_ms=rr_intervals_ms,
    )

    df_hz         = metrics.get("df_hz", 0.0)
    spec_power    = metrics.get("spec_power_4_10", 0.0)
    amp_ptp_mv    = metrics.get("amp_ptp_mv", 0.0)
    instability   = metrics.get("instability", 0.0)
    sqi           = metrics.get("sqi", 0.5)
    sampen        = metrics.get("sampen", 0.0)
    lpm           = metrics.get("lpm", 0.0)
    coherence_rat = metrics.get("coherence_ratio", 1.0)
    incoherent    = metrics.get("coherence_incoherent", False)

    # --------------------------------------------------------
    # 2) PROBS IA
    # --------------------------------------------------------
    p_rf  = float(brain_raw.get("p_rf", 0.0))
    p_cnn = float(brain_raw.get("p_cnn", 0.0))
    p_ens = float(brain_raw.get("p_ens", 0.0))

    # --------------------------------------------------------
    # 3) REGLAS CLÍNICAS (solo las básicas por ahora)
    # --------------------------------------------------------
    decision_rules = "NO_SHOCK"
    rules_conf     = 0.0
    rationale_list = []

    # 3.1 Asistolia / línea plana
    if amp_ptp_mv < 0.15 and lpm < 40:
        decision_rules = "ASYSTOLE"
        rules_conf = 0.95
        rationale_list.append(
            f"Asistolia: amp={amp_ptp_mv:.2f} mV, FC={lpm:.0f} lpm"
        )

    # 3.2 Período refractario
    elif time_since_last_shock < REFRACTORY_PERIOD_SEC:
        decision_rules = "NO_SHOCK_REF"
        rules_conf = 0.9
        rationale_list.append(
            f"Refractario: {time_since_last_shock:.0f}s < {REFRACTORY_PERIOD_SEC}s"
        )

    # 3.3 SQI malo
    elif sqi < 0.6:
        decision_rules = "NO_SHOCK_SQI"
        rules_conf = 0.8
        rationale_list.append(f"SQI bajo: {sqi:.2f}")

    # 3.4 Incoherencia FC / df_hz → probable artefacto
    elif incoherent:
        decision_rules = "NO_SHOCK_INCOHERENT"
        rules_conf = 0.85
        rationale_list.append(f"Incoherencia HR/DF: ratio={coherence_rat:.1f}")

    # 3.5 Patrón muy compatible con FV
    elif (
        instability > 7.0
        and sampen > 1.2
        and spec_power > 0.3
        and p_ens > HIGH_RISK_THRESHOLD
    ):
        decision_rules = "SHOCK_ADVISED_VF"
        rules_conf = min(0.95, 0.7 + 0.3 * p_ens)
        rationale_list.append(
            f"VF: instab={instability:.1f}, SampEn={sampen:.2f}, "
            f"spec={spec_power:.2f}, p_ens={p_ens:.3f}"
        )

    # 3.6 Patrón compatible con TV rápida
    elif (
        4.0 < instability < 6.5
        and 3.0 < df_hz < 8.0
        and p_ens > SHOCK_DECISION_THRESHOLD
    ):
        decision_rules = "SHOCK_ADVISED_VT"
        rules_conf = p_ens
        rationale_list.append(
            f"TV: df={df_hz:.1f} Hz, instab={instability:.1f}, "
            f"p_ens={p_ens:.3f}"
        )

    # 3.7 Ritmo organizado muy probable
    elif instability < 3.0 and df_hz > 8.0 and p_ens < 0.40:
        decision_rules = "NO_SHOCK_ORGANIZED"
        rules_conf = 0.9
        rationale_list.append(
            f"Ritmo organizado: instab={instability:.1f}, df={df_hz:.1f} Hz"
        )

    # 3.8 Fallback: IA pura
    else:
        if p_ens >= SHOCK_DECISION_THRESHOLD:
            decision_rules = "SHOCK_ADVISED_IA"
            rules_conf = p_ens
            rationale_list.append(f"IA pura: p_ens={p_ens:.3f}")
        else:
            decision_rules = "NO_SHOCK_IA"
            rules_conf = 1.0 - p_ens
            rationale_list.append(f"IA descarta: p_ens={p_ens:.3f}")

    # --------------------------------------------------------
    # 4) SCORES 70/30 (reglas / IA)
    # --------------------------------------------------------
    # score numérico de reglas
    if "SHOCK" in decision_rules:
        rules_score = 100.0 * rules_conf
    elif "ASYSTOLE" in decision_rules:
        rules_score = -100.0
    else:
        rules_score = 0.0

    ia_score = 100.0 * p_ens
    score_combined = 0.70 * rules_score + 0.30 * ia_score

    # Decisión final simplificada para el Core
    if "SHOCK" in decision_rules and score_combined >= 70.0:
        final_decision = "SHOCK"
    elif "ASYSTOLE" in decision_rules:
        final_decision = "NO_SHOCK_ASYS"
    else:
        final_decision = "NO_SHOCK"

    # Esta es la etiqueta que verá la máquina de estados:
    # Asistolia → queremos CPR, no shock
    if final_decision == "NO_SHOCK_ASYS":
        decision_for_fsm = "CPR_ALERT"
    else:
        decision_for_fsm = final_decision

    return {
        # Para el Core / FSM
        "decision": decision_for_fsm,        # lo que usará v10_step
        "final_decision": final_decision,    # etiqueta “clínica”
        "rules_decision": decision_rules,
        "rules_confidence": float(rules_conf),
        "rules_rationale": " | ".join(rationale_list),

        # Scores
        "p_rf": p_rf,
        "p_cnn": p_cnn,
        "p_ens": p_ens,
        "score_rules": float(rules_score),
        "score_ia": float(ia_score),
        "score_combined": float(score_combined),

        # Métricas cerebrales
        "brain_metrics": {
            "df_hz": float(df_hz),
            "spec_power_4_10": float(spec_power),
            "amp_ptp_mv": float(amp_ptp_mv),
            "instability": float(instability),
            "sqi": float(sqi),
            "sampen": float(sampen),
            "lpm": float(lpm),
            "coherence_ratio": float(coherence_rat),
            "coherence_incoherent": bool(incoherent),
        },

        # Contexto
        "time_since_last_shock": float(time_since_last_shock),
        "timestamp": time.time(),
    }