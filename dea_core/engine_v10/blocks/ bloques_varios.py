# =====================================================
# MÉTRICA: ANÁLISIS COMPLETO DE RITMO (OPCIONAL)
# =====================================================

def metric_rhythm_analysis(
    lpm_data: Dict[str, Any],  # Salida de compute_lpm_v10
    sqi: float = 1.0,  # SQI normalizado 0-1
) -> Dict[str, Any]:
    """
    Métrica completa de análisis de ritmo.
    Combina LPM, confianza, variabilidad RR.
    """
    
    # ===== VALIDACIÓN SQI (debe ser 0-1) =====
    if not 0.0 <= sqi <= 1.0:
        sqi = 1.0  # Valor por defecto si SQI inválido
    
    # Extraer datos
    lpm = lpm_data.get("lpm", 0.0)
    confidence = lpm_data.get("confidence", 0.0)
    rr_cv = lpm_data.get("rr_cv", 0.0)
    n_beats = lpm_data.get("n_beats", 0)
    rescue_mode = lpm_data.get("rescue_mode", False)
    
    # 1. Puntuación clínica básica
    clinical = metric_lpm_clinical_score(lpm, confidence)
    
    # 2. Análisis de regularidad (PESOS AJUSTADOS)
    regularity = "UNKNOWN"
    regularity_score = 0.0
    
    if n_beats >= 3:
        if rr_cv < 0.1:
            regularity = "VERY_REGULAR"
            regularity_score = -1.0  # AUMENTADO: fuerte indicio sinusal/SVT
        elif rr_cv < 0.2:
            regularity = "REGULAR"
            regularity_score = -0.3  # Ajustado
        elif rr_cv < 0.4:
            regularity = "MODERATELY_IRREGULAR"
            regularity_score = +0.5  # AUMENTADO: sospecha TV/VF
        else:
            regularity = "VERY_IRREGULAR"
            regularity_score = +1.0  # AUMENTADO: fuerte indicio VF
    
    # 3. Calidad del análisis
    quality = "POOR"
    quality_score = 0.0
    
    if n_beats < 3:
        quality = "INSUFFICIENT_BEATS"
        quality_score = -1.0
    elif confidence < 0.3:
        quality = "LOW_CONFIDENCE"
        quality_score = -0.5
    elif sqi < 0.6:
        quality = "POOR_SIGNAL_QUALITY"
        quality_score = -0.3
    elif sqi < 0.8:
        quality = "MODERATE_SIGNAL_QUALITY"
        quality_score = -0.1
    else:
        quality = "GOOD_SIGNAL_QUALITY"
        quality_score = 0.0
    
    # 4. Score combinado (para BrainRules)
    # Base: puntuación clínica ponderada
    base_score = clinical["score_weighted"]
    combined_score = base_score + regularity_score + quality_score
    
    # Normalizar a rango [-3, +3]
    combined_score = float(np.clip(combined_score, -3.0, 3.0))
    
    return {
        # Datos crudos
        "lpm": float(lpm),
        "confidence": float(confidence),
        "rr_cv": float(rr_cv),
        "n_beats": int(n_beats),
        "rescue_mode": bool(rescue_mode),
        
        # Análisis
        "clinical_score_raw": clinical["score_raw"],
        "clinical_score_weighted": clinical["score_weighted"],
        "clinical_interpretation": clinical["interpretation"],
        
        # Regularidad (PESOS AJUSTADOS)
        "regularity": regularity,
        "regularity_score": float(regularity_score),
        
        # Calidad
        "quality": quality,
        "quality_score": float(quality_score),
        "sqi_used": float(sqi),
        
        # Resultado final
        "combined_score": float(combined_score),
        "flags": clinical["flags"] + [f"REGULARITY_{regularity}", f"QUALITY_{quality}"],
        
        # Metadatos
        "metric_name": "rhythm_analysis",
    }


SPEC - POWER

# =====================================================
# 2) FUNCIONES DE AJUSTE POR CONTEXTO
# =====================================================

def _handle_ultra_high_spec(
    sp: float,
    df_hz: Optional[float],
    sqi: Optional[float],
    amp_ptp: Optional[float],
    cpr_detected: bool
) -> Tuple[int, List[str], Dict[str, Any]]:
    """
    Maneja casos con SPEC-Power > 95% (probable artefacto).
    """
    flags = ["ULTRA_HIGH_SPEC_POWER"]
    details = {
        "base_score": 0,
        "zone": "ULTRA_HIGH_ZONE",
        "reason": "SPEC extremadamente alto, verificar artefactos"
    }
    
    score = 0
    
    # Si hay RCP, es casi seguro artefacto
    if cpr_detected:
        flags.append("CPR_DETECTED_WITH_ULTRA_HIGH_SPEC")
        score = -3
        details["recommendation"] = "NO_SHOCK_CPR_ARTIFACT"
        return score, flags, details
    
    # Si DF está fuera de rango FV, probable artefacto
    if df_hz is not None and np.isfinite(df_hz):
        if df_hz < 3.0 or df_hz > 9.0:
            flags.append(f"DF_OUTSIDE_FV_RANGE_{df_hz:.1f}Hz")
            score = -2
            details["recommendation"] = "NO_SHOCK_ARTIFACT_LIKELY"
            return score, flags, details
    
    # Si SQI es muy bajo, señal mala calidad
    if sqi is not None and sqi < 0.3:
        flags.append("LOW_SQI_WITH_ULTRA_HIGH_SPEC")
        score = -2
        details["recommendation"] = "NO_SHOCK_POOR_SIGNAL"
        return score, flags, details
    
    # Si llegamos aquí, podría ser FV real pero extremo
    flags.append("EXTREME_FV_POSSIBLE_BUT_VERIFY")
    score = +2  # Moderado positivo, pero necesita verificación
    details["recommendation"] = "SHOCK_CONSIDER_WITH_CAUTION"
    
    return score, flags, details


def _adjust_for_dominant_frequency(df_hz: float, spec_power: float) -> Tuple[int, List[str]]:
    """
    Ajusta puntuación basado en frecuencia dominante.
    """
    adjustment = 0
    flags = []
    
    # Rango óptimo FV: 4-7 Hz
    if 4.0 <= df_hz <= 7.0:
        adjustment += 1
        flags.append("DF_IN_OPTIMAL_FV_RANGE")
    
    # Rango aceptable FV: 3.5-8.5 Hz
    elif 3.5 <= df_hz <= 8.5:
        # Sin ajuste, está en rango aceptable
        flags.append("DF_IN_ACCEPTABLE_FV_RANGE")
    
    # Muy baja frecuencia (< 3 Hz)
    elif df_hz < 3.0:
        adjustment -= 2
        flags.append("DF_VERY_LOW_ASYS_OR_ARTIFACT")
    
    # Frecuencia muy alta (> 9 Hz) - probable artefacto
    elif df_hz > 9.0:
        adjustment -= 2
        flags.append("DF_VERY_HIGH_ARTIFACT_LIKELY")
    
    # Frecuencia alta (8.5-9 Hz) con SPEC alto - posible artefacto
    elif 8.5 < df_hz <= 9.0 and spec_power > 50:
        adjustment -= 1
        flags.append("DF_HIGH_WITH_HIGH_SPEC")
    
    return adjustment, flags


def _adjust_for_signal_quality(sqi: float, spec_power: float) -> Tuple[int, List[str]]:
    """
    Ajusta basado en calidad de señal.
    sqi: 0 (mala) a 1 (excelente)
    """
    adjustment = 0
    flags = []
    
    if sqi >= 0.8:
        # Excelente calidad - confiar más en SPEC
        adjustment += 1
        flags.append("EXCELLENT_SQI")
    
    elif sqi >= 0.6:
        # Buena calidad
        flags.append("GOOD_SQI")
        # Sin ajuste
    
    elif sqi >= 0.4:
        # Calidad moderada - ser cauteloso
        adjustment -= 1
        flags.append("MODERATE_SQI")
    
    elif sqi >= 0.2:
        # Mala calidad - desconfiar de SPEC alto
        adjustment -= 2
        flags.append("POOR_SQI")
        
        # Si SPEC es alto con SQI bajo, probable artefacto
        if spec_power > 50:
            adjustment -= 1
            flags.append("HIGH_SPEC_WITH_POOR_SQI")
    
    else:  # sqi < 0.2
        # Calidad muy mala - ignorar SPEC
        adjustment -= 3
        flags.append("VERY_POOR_SQI_IGNORE_SPEC")
    
    return adjustment, flags


def _adjust_for_amplitude(amp_ptp: float) -> Tuple[int, List[str]]:
    """
    Ajusta basado en amplitud pico-pico.
    amp_ptp: mV (asumiendo escala estándar ECG)
    """
    adjustment = 0
    flags = []
    
    # Amplitud normal para FV: 0.2-2.0 mV
    if 0.2 <= amp_ptp <= 2.0:
        adjustment += 1
        flags.append("AMP_IN_FV_RANGE")
    
    # Amplitud muy baja (< 0.1 mV) - posible FV fine o asistolia
    elif amp_ptp < 0.1:
        adjustment -= 2
        flags.append("AMP_VERY_LOW_FV_FINE_OR_ASYS")
    
    # Amplitud baja (0.1-0.2 mV) - FV fine posible
    elif amp_ptp < 0.2:
        adjustment -= 1
        flags.append("AMP_LOW_FV_FINE_POSSIBLE")
    
    # Amplitud muy alta (> 2.5 mV) - posible artefacto
    elif amp_ptp > 2.5:
        adjustment -= 1
        flags.append("AMP_VERY_HIGH_ARTIFACT_POSSIBLE")
    
    return adjustment, flags


def _adjust_for_cpr_detection(spec_power: float, df_hz: Optional[float]) -> Tuple[int, List[str]]:
    """
    Ajuste cuando se detecta patrón de RCP.
    """
    adjustment = 0
    flags = ["CPR_DETECTED"]
    
    # RCP casi siempre causa artefactos que parecen FV
    # Penalización fuerte si SPEC es alto
    if spec_power > 40:
        adjustment -= 3
        flags.append("CPR_WITH_HIGH_SPEC_LIKELY_ARTIFACT")
    
    elif spec_power > 20:
        adjustment -= 2
        flags.append("CPR_WITH_MODERATE_SPEC")
    
    else:
        adjustment -= 1
        flags.append("CPR_WITH_LOW_SPEC")
    
    # Si DF está en rango típico de RCP (1-2 Hz), confirmar
    if df_hz is not None and 1.0 <= df_hz <= 2.0:
        adjustment -= 1
        flags.append("CPR_DF_IN_RCP_RANGE")
    
    return adjustment, flags


def _adjust_for_confidence(confidence: float) -> Tuple[int, List[str]]:
    """
    Ajusta basado en confianza en la medición SPEC.
    confidence: 0-100%
    """
    adjustment = 0
    flags = []
    
    if confidence >= 90:
        adjustment += 1
        flags.append("HIGH_CONFIDENCE_SPEC")
    
    elif confidence >= 70:
        # Sin ajuste, confianza adecuada
        flags.append("ADEQUATE_CONFIDENCE_SPEC")
    
    elif confidence >= 50:
        adjustment -= 1
        flags.append("MODERATE_CONFIDENCE_SPEC")
    
    elif confidence >= 30:
        adjustment -= 2
        flags.append("LOW_CONFIDENCE_SPEC")
    
    else:  # confidence < 30
        adjustment -= 3
        flags.append("VERY_LOW_CONFIDENCE_SPEC")
    
    return adjustment, flags


# =====================================================
# 3) BLOQUE ENERGÍA COMPLETO
# =====================================================

def bloque_energia_spec_v2(
    ecg_window: np.ndarray,
    fs: float,
    df_hz: Optional[float] = None,
    sqi: Optional[float] = None,
    amp_ptp: Optional[float] = None,
    cpr_detected: bool = False
) -> Dict[str, Any]:
    """
    BLOQUE_ENERGÍA completo que calcula SPEC y asigna puntuación.
    
    Integración directa con brain_rules_v10.
    """
    # Calcular SPEC-Power
    spec_result = compute_spec_power_4_10(ecg_window, fs)
    
    if not spec_result["is_valid_spec"]:
        return {
            "spec_power_4_10": np.nan,
            "band_power_total": 0.0,
            "band_power_fv": 0.0,
            "score_spec_power": 0,
            "spec_flags": spec_result["flags"] + ["SPEC_INVALID"],
            "spec_details": {
                "zone": "INVALID",
                "recommendation": "USE_OTHER_PARAMS",
                "base_score": 0,
                "final_score": 0
            },
            "is_valid": False
        }
    
    # Obtener valores del cálculo SPEC
    spec_value = spec_result["spec_power_4_10"]
    spec_confidence = 100.0 if spec_result["band_power_total"] > 1e-5 else 30.0
    
    # Calcular puntuación con contexto
    score, flags, details = score_spec_power_v2(
        spec_power_4_10=spec_value,
        df_hz=df_hz,
        sqi=sqi,
        amp_ptp=amp_ptp,
        cpr_detected=cpr_detected,
        spec_confidence=spec_confidence
    )
    
    # Combinar flags
    all_flags = spec_result["flags"] + flags
    
    return {
        "spec_power_4_10": float(spec_value),
        "band_power_total": float(spec_result["band_power_total"]),
        "band_power_fv": float(spec_result["band_power_fv"]),
        "score_spec_power": int(score),
        "spec_flags": all_flags,
        "spec_details": details,
        "is_valid": True,
        "spec_raw": {
            "total_power": float(spec_result["band_power_total"]),
            "fv_power": float(spec_result["band_power_fv"]),
            "ratio": float(spec_value)
        }
    }

