Todo lo que has puesto en el ejemplo JSON y en la lógica de BrainRules:
	•	ptp_to_iqr
	•	rms_to_ptp
	•	umbrales (<0.1, 0.1–0.3, etc.)

➜ Eso sí me lo quedo 100%, pero fuera del motor, en BrainRules (o en una capa de “metric scoring”).

Siguiente paso lógico (cuando tú quieras):
definir la regla dura combinada: SQI + AMP + SPEC + VAN como veto final de artefacto

# Conflicto SampEn vs SPEC
Si SampEn > 2.0 y SPEC < 20%:
    "CONFLICTO: alta complejidad pero baja energía caótica"
    Revisar artefacto

# Conflicto SampEn vs VAN
Si SampEn < 0.5 y VAN > 0.5:
    "CONFLICTO: baja complejidad pero alta variabilidad"
    Revisar señal mixta/transición

    VENTAJAS PARA PINTOS-DEA

1. Complementa VAN:

VAN: Cambio de amplitud en el tiempo
SampEn: Estructura de patrones en la señal
Juntas: Visión completa de "caoticidad"
2. Robusto para FV:

Funciona sin detección de QRS
Sensible a patrones caóticos
Menos afectado por outliers que VAN
3. Eficiencia Aceptable:

O(N²) pero con N pequeño (500 puntos)
Parámetros fijos para velocidad
Precalculaciones posibles
🎯 CONCLUSIÓN

SampEn es un excelente "trabajador complementario" a VAN:

Motor SampEn debe devolver:

text
{
  "sampen_value": 1.85,        # Sample Entropy (adimensional)
  "sampen_m": 2,               # Longitud de patrón usada
  "sampen_r": 0.125,           # Tolerancia (en mV o adimensional)
  "matches_m": 45,             # Número de coincidencias para m
  "matches_mplus1": 12,        # Número de coincidencias para m+1
  "is_valid": True,            # Cálculo matemáticamente válido
  "confidence": 0.8,           # Confianza basada en coincidencias
  "flags": []                  # Flags técnicos
}
BrainRules luego:

Aplica tabla de scores (-3 a +2)
Verifica consistencia con VAN, SPEC, DF
Decide peso final en decisión de shock

Te integro SampEn + VAN + SPEC en una regla de coherencia FV real vs artefacto, que es donde este bloque va a marcar la diferencia de verdad.

Si quieres, siguiente paso: definimos en texto cómo BrainRules debería combinar VAN + SampEn + SDNN en un mini “sub-bloque de regularidad/caos” para tener muy clara la lógica antes de meternos en código.

Dónde le ponemos el corte (umbrales SDNN)

Yo lo dejaría así, solo en BrainRules:
	•	Caso 1 – Metronómico duro (TV mono clara):
	•	Condición:
	•	lpm > 150
	•	sdnn < 15 ms
	•	Acción:
	•	score_sdnn = -2 (o incluso -3 si quieres ser muy conservador)
	•	Flag: SDNN_METRONOMIC_TV_SUSPECTED
	•	Caso 2 – Regular pero no extremo:
	•	Condición:
	•	lpm > 120
	•	15 ms ≤ sdnn < 40 ms
	•	Acción:
	•	score_sdnn = -1
	•	Flag: SDNN_REGULAR_RHYTHM
	•	Resto:
	•	sdnn ≥ 40 ms → score_sdnn = 0
	•	Nunca suma puntos a SHOCK, solo puede restar (freno).

Y muy importante:
⚠️ SDNN nunca decide solo.
Solo corrige (“COR”) cuando el resto del equipo va muy lanzado hacia SHOCK.

En qué parte del “core” entra

Si lo piensas en orden:
	1.	Core duro del DEA (rápido):
	•	SQI → AMP → DF_HZ + SPEC + VAN + SampEn → brain_score_base
	2.	Corrección corta y rápida (COR):
	•	Si hay RR decentes → calculas SDNN
	•	Aplicas el score_sdnn al final:
	•	brain_score_final = brain_score_base + score_sdnn

De esta forma SDNN:
	•	No estorba cuando no hay ritmo organizado (FV pura → sin RR fiables).
	•	Sí frena cuando parece “máquina de coser” (TV mono) y el resto del cerebro se está calentando para chocar.

Si quieres, siguiente paso te lo escribo en pseudo-código de BrainRules para que veas exactamente dónde meter el SDNN sin tocar el motor.

 INTEGRACIÓN CON OTROS TRABAJADORES

Matriz de Consistencia:

Condición	RPM	Ritmo	Interpretación	Acción
PCR real	0-2 (apnea)	FV/TV	PCR confirmada	SHOCK
TV con respiración	12-20	TV	NO PCR, TV estable	NO SHOCK (TV)
Gasping + FV	4-10 irregular	FV	PCR con respiración agónica	SHOCK
Taquipnea + SVT	25-35	SVT	Ansiedad/dolor, NO PCR	NO SHOCK
Reglas de Integración BrainRules:

python
def integrate_rpm_in_decision(rpm_data, rhythm_data):
    """
    Integra RPM en decisión de shock.
    """
    if not rpm_data["is_valid"]:
        return 0  # Neutro, no información
    
    rpm = rpm_data["rpm"]
    
    # Si ritmo es organizado (TV/SVT) Y paciente respira → NO PCR
    if rhythm_data["is_organized"] and rpm > 8:
        return -2  # Fuerte NO shock
    
    # Si ritmo es FV Y apnea/gasping → PCR probable
    if rhythm_data["is_fv_likely"] and rpm < 3:
        return +1  # Leve SHOCK (confirmación)
    
    # Casos intermedios
    if 3 <= rpm <= 8:  # Bradipnea
        return -1  # Leve NO shock
    
    return 0  # Neutro

Trabajador RPM

Wrapper clínico para Brain Rules

TABLA DE INTEGRACIÓN MULTIPARAMÉTRICA

Parámetro	Peso Relativo	Ventana Temporal	Combinación con	Validación Cruzada
RPM	0.25	2-5 minutos	Amplitud, Patrón	Consistencia interna señal
Variabilidad RPM	0.20	1-3 minutos	Tendencia, Consistencia	Excluir artefactos
Patrón Respiratorio	0.30	5-10 minutos	RPM, Cardio-Resp	Especificidad alta
Cardio-Resp Coupling	0.15	3-5 minutos	RPM, Variabilidad	Coherencia fisiológica
Amplitud Resp.	0.10	2-4 minutos	RPM, Patrón	Confirmación esfuerzo
Tendencia	0.25	10-30 minutos	Todos parámetros	Direccionalidad consistente


# ==============================================================================
# 3. BLOQUE COMPLETO PARA BRAINRULES
# ==============================================================================

def metric_sampen_block(
    sampen_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Bloque clínico completo de Entropía para BrainRules (V10).
    """
    # 1. Extraer datos del motor
    val = float(sampen_data.get("sampen", 0.0))
    sigma = float(sampen_data.get("sigma_input_mv", 0.0))
    matches = int(sampen_data.get("matches_m", 0))
    motor_valid = bool(sampen_data.get("is_valid", False))
    motor_flags = sampen_data.get("flags", [])

    # 2. Validez y confianza
    is_valid, conf, val_flags = _validate_sampen_stats(
        motor_valid, sigma, matches, motor_flags
    )

    # 3. Score
    if is_valid:
        raw_score, score_flags = score_sampen_v10(val, conf)

        # Protección del score con confianza (nunca anula por completo)
        if conf < 1.0 and raw_score != 0:
            adjusted_score = int(np.sign(raw_score) * max(1, abs(round(raw_score * conf))))
            if adjusted_score != raw_score:
                score_flags.append(f"SAMPEN_SCORE_DAMPENED_{raw_score}_TO_{adjusted_score}")
            score = adjusted_score
        else:
            score = raw_score
    else:
        score = 0
        score_flags = []

    # 4. Empaquetado final
    return {
        "sampen": round(val, 3),
        "score_sampen": int(score),
        "confidence": conf,
        "sampen_flags": motor_flags + val_flags + score_flags,
        "is_valid": is_valid,
        "metric_name": "sampen_v10"
    }

# ==================
# 9) RPM (resp rate)
# ==================

from typing import List, Tuple

def score_edr_v10(
    rpm: float,
    confidence: float
) -> Tuple[int, List[str]]:
    """
    TABLA CLÍNICA EDR / RPM V10
    
    Filosofía:
      - Este bloque SOLO RESTA (veto de shock).
      - NUNCA empuja al shock.
      - Ignora GASPING para no frenar FV real.
      - Solo veta cuando hay respiración eficaz clara.
    
    Condición previa:
      confidence > 0.40
    """

    flags: List[str] = []

    # -------------------------------------------------
    # 0. FILTRO DE CONFIANZA
    # -------------------------------------------------
    if confidence <= 0.40:
        return 0, ["RPM_LOW_CONFIDENCE_IGNORE"]

    # -------------------------------------------------
    # 1. < 6 RPM → MUY LENTO / APNEA
    # -------------------------------------------------
    if rpm < 6.0:
        flags.append("RPM_TOO_SLOW")
        return 0, flags  # Neutro (puede ser PCR real)

    # -------------------------------------------------
    # 2. 6 – 10 RPM → ZONA GASPING
    # -------------------------------------------------
    if rpm < 10.0:
        flags.append("RPM_GASPING_ZONE")
        return 0, flags  # Neutro (NO vetar shock)

    # -------------------------------------------------
    # 3. 10 – 25 RPM → VIDA / ROSC
    # -------------------------------------------------
    if rpm <= 25.0:
        flags.append("RPM_SIGNS_OF_LIFE")
        return -3, flags  # VETO FUERTE

    # -------------------------------------------------
    # 4. 25 – 35 RPM → TAQUIPNEA
    # -------------------------------------------------
    if rpm <= 35.0:
        flags.append("RPM_TACHYPNEA")
        return -2, flags  # VETO MEDIO

    # -------------------------------------------------
    # 5. > 35 RPM → EXTREMO
    # -------------------------------------------------
    flags.append("RPM_EXTREME_FAST")
    return -1, flags  # VETO SUAVE
    
# ===========================
# 10) Coherencia df_hz vs LPM
# ===========================

def compute_coherence_df_lpm(df_hz, lpm):
    """
    Devuelve un ratio y un flag de incoherencia.
    lpm_teorico = df_hz * 60
    ratio = lpm_teorico / max(lpm,1)
    """
    lpm_theoretical = df_hz * 60.0
    if lpm <= 0:
        return np.inf, True

    ratio = lpm_theoretical / lpm

    # Incoherencia extrema (lo que querías evitar)
    incoherent = (ratio > 2.5) or (ratio < 0.4)
    return float(ratio), bool(incoherent)


# pintos_rules_v10.py

from typing import Dict, Any


def detect_fv_pattern(metrics: Dict[str, Any]) -> bool:
    """
    Detector mínimo de patrón FV:
      - df_hz en rango [3, 10] Hz
      - % energía 4–10 Hz alto
      - LPM alto (>120)
    Se refinará más adelante.
    """
    df_block = metrics.get("df", {})
    spec_block = metrics.get("spec", {})
    lpm_block = metrics.get("lpm", {})

    df_hz = float(df_block.get("df_hz", 0.0))
    spec_4_10 = float(spec_block.get("spec_power_4_10", 0.0))
    lpm = float(lpm_block.get("lpm", 0.0))

    # condiciones muy simples, solo para tener pipeline
    cond_df = 3.0 <= df_hz <= 10.0
    cond_spec = spec_4_10 >= 50.0   # % de energía FV
    cond_lpm = lpm >= 120.0

    return bool(cond_df and cond_spec and cond_lpm)


def should_shock_v10(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Regla de decisión de shock basada en:
      1) Estructura cardíaca (SQI)
      2) Nivel de ruido (NoiseIndex)
      3) Patrón FV presente
    """
    sqi_block = metrics.get("sqi", {})
    noise_block = metrics.get("noise", {})

    # De momento usamos el SQI total como "sqi_struct"
    sqi_struct = float(sqi_block.get("sqi", 0.0))

    noise_index = float(noise_block.get("noise_index", 0.0))
    noise_category = str(noise_block.get("category", "UNKNOWN"))
    noise_valid = bool(noise_block.get("is_valid", False))

    is_fv = detect_fv_pattern(metrics)

    # UMBRALES PROVISIONALES – se ajustarán con bases reales
    SQI_STRUCT_THRESHOLD = 0.60
    NOISE_THRESHOLD = 0.45  # frontera MEDIUM/HIGH

    sqi_ok = sqi_struct >= SQI_STRUCT_THRESHOLD
    noise_ok = (noise_index < NOISE_THRESHOLD) and noise_valid
    fv_ok = is_fv

    can_shock = sqi_ok and noise_ok and fv_ok

    return {
        "shock_recommended": bool(can_shock),
        "reason": (
            "FV detectada con señal aceptable"
            if can_shock else
            "Señal demasiado ruidosa o estructura no fiable"
        ),
        "sqi_struct": sqi_struct,
        "noise_index": noise_index,
        "noise_category": noise_category,
        "is_fv": bool(is_fv),
        "flags": {
            "sqi_ok": sqi_ok,
            "noise_ok": noise_ok,
            "fv_detected": fv_ok,
        },
    }

    σ=0.10 → SQI_struct=0.72, NI=0.41 (MEDIUM), DF=5.1 Hz → SHOCK PERMITIDO

    glob_valid = (SQI_total >= 0.30) and (NoiseIndex <= 0.45)

good_train_mask = (
    (glob_valid == True) &
    (SQI_total >= 0.70) &
    (NoiseIdx <= 0.35)
)
very_bad_mask = (SQI_total < 0.40) | (Cat == "HIGH")
grey_mask     = (SQI_total >= 0.40) & (SQI_total < 0.70)
good_mask     = (SQI_total >= 0.70) & (Cat == "LOW")

EL FALLO RESIDUAL (Y CÓMO MATARLO)

Hay un patrón preocupante en algunas ventanas:

t=300.0: LPM: 126.6, LPM_RR: 227, LPM_ACF: 53.

El sistema promedió (ponderado) y dio 126.

Problema: 126 es taquicardia (shockable?), pero 53 es bradicardia. La diferencia es vida o muerte.

Causa: Cuando RR y ACF difieren tanto (ratio > 4), promediar es peligroso.

Solución Final para LPM (The "Veto de Discrepancia Máxima"):

Si la diferencia entre LPM_RR y LPM_ACF es mayor a 40 LPM (o 50%), NO PROMEDIES.

Si el ruido es alto (NoiseIndex > 0.4) → Confía en ACF (es más robusto al ruido muscular).

Si el ruido es bajo → Confía en RR (es más preciso).

if df_result["df_tag"] == "clean_single_peak" and df_result["df_strength"] == "strong":
    # DF apoya FUERTE un patrón tipo FV

    # Salida de LPM (módulo morfológico)
p_shock_lpm = ...   # probabilidad de shock según morfología

# Peso DF según etiqueta
df_weight = get_df_weight(df_tag)

# “Alineación” de DF_HZ en modo simple:
# - Ritmos rápidos (df_hz > 2.5 Hz) tienden a apoyar shock
# - Ritmos lentos o fisiológicos ordenados tienden a neutralizarlo

# Ejemplo de score combinado:
if df_tag in ["physiological_clean", "physiological_acceptable", "physiological_weak"]:
    # Si DF dice que “hay ritmo organizado fisiológico”
    # puede bajar la agresividad de un p_shock alto dudoso:
    p_final = (1 - df_weight) * p_shock_lpm
elif df_tag == "clean_single_peak":
    # Este es tu "billete dorado" de FV/TV caótica
    p_final = max(p_shock_lpm, 0.9)
else:
    # DF inválido o no fisiológico → dejamos que decida LPM solo
    p_final = p_shock_lpm

    def combine_lpm_df(p_shock_lpm: float,
                   df_info: dict) -> tuple[float, str]:
    """
    Fusión simple entre:
    - p_shock_lpm: probabilidad de shock del módulo morfológico (LPM / RF / CNN)
    - df_info: dict devuelto por compute_df_hz_v10

    Devuelve:
    - p_final: probabilidad de shock ajustada
    - reason: texto corto para logging
    """

    df_tag         = df_info.get("df_tag", "invalid")
    df_hz          = float(df_info.get("df_hz", 0.0))
    df_confidence  = float(df_info.get("df_confidence", 0.0))
    df_rel_power   = float(df_info.get("df_rel_power", 0.0))
    df_strength    = df_info.get("df_strength", None)
    is_valid_df    = bool(df_info.get("is_valid_df", False))
    flags          = df_info.get("flags", [])

    # 0) DF inválido o claramente no fisiológico → lo ignoramos
    if (not is_valid_df) or (df_tag in ["invalid", "non_physiological"]):
        return p_shock_lpm, "df_ignored_invalid_or_non_physiological"

    # 1) Peso general de DF
    w = get_df_weight(df_tag, df_confidence, df_rel_power, df_strength)

    # 2) Caso especial: clean_single_peak (candidata FV/TV)
    #    Aquí DF actúa como PRO-SHOCK
    if df_tag == "clean_single_peak":
        # Target agresivo de shock
        target_shock = 0.95

        # Si la confianza es fuerte, aseguramos un empuje mínimo alto
        if df_confidence >= STRONG_CONFIDENCE:
            w_boost = max(w, 0.7)
        elif df_confidence >= MEDIUM_CONFIDENCE:
            w_boost = max(w, 0.5)
        else:
            w_boost = max(w, 0.3)

        p_final = (1.0 - w_boost) * p_shock_lpm + w_boost * target_shock
        return p_final, "df_boost_clean_single_peak"

    # 3) DF fisiológico en banda → ANTI-SHOCK
    physio_tags = {"physiological_clean",
                   "physiological_acceptable",
                   "physiological_weak"}

    if df_tag in physio_tags and \
       PHYSIOLOGICAL_BAND[0] <= df_hz <= PHYSIOLOGICAL_BAND[1]:

        # Objetivo de “no shock” muy bajo
        target_no_shock = 0.05

        p_final = (1.0 - w) * p_shock_lpm + w * target_no_shock
        return p_final, "df_suppressed_by_physiological_rhythm"

    # 4) Fisiológico pero df_hz fuera de banda → de momento, no tocamos
    #    (casos raros, los puedes revisar luego por flags)
    return p_shock_lpm, "df_no_effect"

    como lo enchufas

    # 1) Probabilidad morfológica (LPM / RF / CNN, etc.)
p_shock_lpm = p_shock_morphology   # lo que ya tengas

# 2) Info DF_HZ (dict que ya generas con compute_df_hz_v10)
df_info = df_result  # {'df_hz', 'df_confidence', 'df_rel_power', 'df_tag', ...}

# 3) Fusión
p_shock_final, df_reason = combine_lpm_df(p_shock_lpm, df_info)

# 4) Logging (muy importante para afinar)
row = {
    "t_ini": t_ini,
    "p_shock_lpm": p_shock_lpm,
    "p_shock_final": p_shock_final,
    "df_hz": df_info.get("df_hz"),
    "df_tag": df_info.get("df_tag"),
    "df_confidence": df_info.get("df_confidence"),
    "df_rel_power": df_info.get("df_rel_power"),
    "df_strength": df_info.get("df_strength"),
    "df_reason": df_reason,
}

Ajuste por coherencia con instability (opcional, recomendado)
	•	Si instability es alta pero sdnn < 15: probablemente TV monomórfica → mantén -1 (frena “caos falso”).
	•	Si sqi < 0.6 o noise_cat != LOW: score = 0 (ignora SDNN).

Peso en bloque CAOS: bajo (p.ej. 10–15%) y nunca veto.

EXCEPCIÓN VITAL “TRAMPA TV” (override del -1)

Si SDNN < 15 y además:
	•	LPM > 160
	•	QRS > 120 ms

➡️ Forzar SHOCK (ignorar la penalización de SDNN).
Flag: SDNN_TRAP_MONO_VT_OVERRIDE

Excepción vital: “Trampa TV”

Existe un escenario clínico crítico donde SDNN puede inducir a error:
Taquicardia Ventricular Monomórfica rápida, que es letal pero muy regular.

Condición de override (ambas obligatorias):
	•	LPM > 160
	•	QRS > 120 ms

Acción:
	•	Se ignora la penalización SDNN = -1
	•	Se fuerza la decisión de SHOCK
	•	Flag: SDNN_TRAP_MONO_VT_OVERRIDE

Justificación clínica
	•	La TV monomorfa puede tener SDNN bajo pero es desfibrilable
	•	Penalizarla sin corrección produciría falsos negativos críticos
	•	El override integra frecuencia + morfología ventricular
	•	Este enfoque está alineado con algoritmos profesionales y guías AHA/ERC

Conclusión

SDNN en V10:
	•	Actúa como filtro de regularidad
	•	Refuerza la interpretación de caos junto a Instability y SampEn
	•	Incluye una excepción vital de seguridad
	•	Mejora la robustez del sistema sin aumentar complejidad

👉 Es exactamente el uso correcto y seguro de SDNN en un DEA moderno.

Si quieres, el siguiente paso lógico es:
	•	Definir formalmente el “Bloque Caos” (Instability + SampEn + SDNN) con pesos

    confianza simple (solo por sanidad del dato; el “is_valid” lo pone el bloque SDNN)
    # Aquí no sobrepensamos: si llega un valor válido, damos confianza 1.0.
    confidence = 1.0

    # override trampa TV (solo si SDNN penaliza)
    override_shock = False
    if score_raw == -1:
        if (lpm is not None and np.isfinite(lpm) and lpm > 160.0) and \
           (qrs_width_ms is not None and np.isfinite(qrs_width_ms) and qrs_width_ms > 120.0):
            override_shock = True
            flags.append("SDNN_TRAP_MONO_VT_OVERRIDE")


 LPM


    # ===== FILTROS POR VALORES EXTREMOS LPM (ARTEFACTOS) =====
    
    # 1. LPM imposiblemente alto (ruido/artefacto)
    if lpm > 350:  # >350 LPM = RR < 171 ms (imposible fisiológicamente)
        flags.append("LPM_EXTREME_NOISE")
        return {
            "score_raw": 0,
            "score_weighted": 0.0,
            "interpretation": "Ruido/artefacto extremo (LPM > 350)",
            "confidence": confidence,
            "flags": flags,
            "lpm": float(lpm),
            "metric_name": "lpm_clinical_score",
        }
    
    # 2. LPM extremo pero posible (ej: FV muy rápida)
    elif lpm > 300:  # 300-350 LPM (raro pero posible en FV muy rápida)
        flags.append("LPM_EXTREME_VALUE")
        # No retornamos, continuamos con tabla normal
    
    # 3. LPM imposiblemente bajo (electrodo desconectado)
    if lpm < 20:  # <20 LPM = RR > 3000 ms (imposible)
        flags.append("LPM_EXTREME_LOW")
        return {
            "score_raw": 0,
            "score_weighted": 0.0,
            "interpretation": "LPM extremo bajo / posible asistolia",
            "confidence": confidence,
            "flags": flags,
            "lpm": float(lpm),
            "metric_name": "lpm_clinical_score",
        }


        herzios

        # ===== 3. PONDERAR POR CONFIANZA =====
    confidence_weight = float(np.clip(df_confidence, 0.0, 1.0))
    score_weighted = float(score_raw * confidence_weight)
    
    # Flags por confianza
    if df_confidence < 0.6:
        metric_flags.append("DF_MEDIUM_CONFIDENCE")
    else:
        metric_flags.append("DF_HIGH_CONFIDENCE")
    
    # Flag potencia relativa
    df_rel_power = df_data.get("df_rel_power", 0.0)
    if df_rel_power < 0.2:
        metric_flags.append("DF_LOW_REL_POWER")
    elif df_rel_power > 0.4 and 5.0 <= df_hz <= 9.0:
        metric_flags.append("DF_HIGH_POWER_VF_ZONE")  # Refuerzo FV
    
    # Flag espectro plano
    spectral_flatness = df_data.get("spectral_flatness", 1.0)
    if spectral_flatness > 0.8:
        metric_flags.append("DF_HIGH_FLATNESS")
    
    # ===== 4. RESULTADO FINAL =====
    return {
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "interpretation": interpretation,
        "df_hz": float(df_hz),
        "confidence": float(df_confidence),
        "rel_power": float(df_rel_power),
        "spectral_flatness": float(spectral_flatness),
        "flags": flags + metric_flags,
        "metric_name": "df_hz_score",
    }


def metric_df_coherence(lpm_data: Dict[str, Any], 
                       df_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Métrica SEPARADA: Coherencia LPM ↔ DF_HZ.
    
    Reglas ajustadas:
      - Si |df_hz - lpm/60| < 0.8 → ritmo organizado
      - Si |df_hz - lpm/60| > 1.5 → ritmo caótico (FV probable)
    """
    lpm = lpm_data.get("lpm", 0.0)
    df_hz = df_data.get("df_hz", 0.0)
    lpm_confidence = lpm_data.get("confidence", 0.0)
    df_confidence = df_data.get("df_confidence", 0.0)
    
    # Validación con confianza mínima 0.4
    if (lpm <= 0 or df_hz <= 0 or 
        lpm_confidence < 0.4 or df_confidence < 0.4):  # AJUSTE: 0.3 → 0.4
        return {
            "coherent": False,
            "difference_hz": 0.0,
            "ratio": 0.0,
            "interpretation": "INVALID_OR_LOW_CONFIDENCE",
            "lpm_hz": 0.0,
            "df_hz": 0.0,
            "metric_name": "df_coherence",
        }
    
    # Cálculos
    lpm_hz = lpm / 60.0
    difference_hz = abs(df_hz - lpm_hz)
    
    # Ratio (0-1, 1=perfecta coherencia)
    ratio = min(lpm_hz, df_hz) / max(lpm_hz, df_hz) if max(lpm_hz, df_hz) > 0 else 0.0
    
    # Interpretación con límite 0.8 Hz
    if difference_hz < 0.8:  # AJUSTE: 0.5 → 0.8 Hz
        interpretation = "HIGHLY_COHERENT"
        coherent = True
        coherence_score = +1.0
    elif difference_hz < 1.2:
        interpretation = "MODERATELY_COHERENT"
        coherent = True
        coherence_score = 0.0
    elif difference_hz < 1.5:
        interpretation = "LOW_COHERENCE"
        coherent = False
        coherence_score = -0.5
    else:
        interpretation = "INCOHERENT"
        coherent = False
        coherence_score = -1.0
    
    return {
        "coherent": bool(coherent),
        "difference_hz": float(difference_hz),
        "ratio": float(ratio),
        "interpretation": interpretation,
        "lpm_hz": float(lpm_hz),
        "df_hz": float(df_hz),
        "coherence_score": float(coherence_score),
        "metric_name": "df_coherence",
    }

from typing import Dict, Any, List, Tuple
import numpy as np


SPEC_POWER

def score_spec_power(
    spec_power_4_10: float,
    df_hz: float | None = None,
    sqi: float | None = None,
    amp_ptp: float | None = None,
) -> Tuple[int, List[str]]:
    """
    Puntuación de SPEC_POWER en 4–10 Hz, con contexto.

    Entrada:
        spec_power_4_10 : % (0–100)
        df_hz           : frecuencia dominante (Hz) o None
        sqi             : 0–1 (calidad de señal) o None
        amp_ptp         : amplitud pico-pico (mV) o similar

    Devuelve:
        score   : int (-3..+3)  (negativo → NO_SHOCK, positivo → SHOCK)
        flags   : lista de etiquetas de contexto
    """
    flags: List[str] = []

    # Validación básica
    if spec_power_4_10 is None or not np.isfinite(spec_power_4_10):
        return 0, ["SPEC_MISSING"]

    # Clamp 0–100 por seguridad
    sp = float(np.clip(spec_power_4_10, 0.0, 100.0))

    # Valores casi nulos → asistolia / no FV
    if sp < 2.0:
        flags.append("SPEC_ALMOST_NO_FV_POWER")
        return -3, flags

    # 🚨 CASO ESPECIAL: > 90% → usar lógica dedicada
    if sp > 90.0:
        score, extra_flags = _score_spec_power_high_case(sp, df_hz, sqi, amp_ptp)
        return int(score), extra_flags

# =====================================================
# BLOQUE DE MÉTRICA ESPECTRAL (USA MOTOR v10)
# =====================================================

def metric_spec_power_block(
    spec_data: Dict[str, Any],   # salida de compute_spec_power_v10
    df_data: Dict[str, Any] | None = None,  # opcional: compute_df_hz_v10
    sqi: float | None = None,
    amp_ptp: float | None = None,
) -> Dict[str, Any]:
    """
    Wrapper de métrica para BrainRules.

    Espera:
      spec_data["spec_power_4_10"]  (%)
      spec_data["band_power_total"]
      spec_data["is_valid_spec"]
      spec_data["flags"]
      spec_data["dominant_frequency"]  (opcional, si el motor lo da)

      df_data["df_hz"] (opcional) si quieres usar DF del otro bloque
    """
    # Extraer valor principal
    sp = spec_data.get("spec_power_4_10", 0.0)

    # Fuente de df_hz: primero DF del propio spec, si existe; si no, de df_data
    df_hz = spec_data.get("dominant_frequency")
    if df_hz is None and df_data is not None:
        df_hz = df_data.get("df_hz")

    score, flags = score_spec_power(
        spec_power_4_10=sp,
        df_hz=df_hz,
        sqi=sqi,
        amp_ptp=amp_ptp,
    )

    return {
        "spec_power_4_10": float(sp),
        "score_spec_power": int(score),
        "spec_flags": spec_data.get("flags", []) + flags,
        "band_power_total": float(spec_data.get("band_power_total", 0.0)),
        "dominant_frequency": float(df_hz) if df_hz is not None and np.isfinite(df_hz) else None,
        "is_valid_spec": bool(spec_data.get("is_valid_spec", False)),
        "metric_name": "spec_power_4_10_score",

INSTABILITY

# -------------------------------
    # 3. Confianza estadística (conservadora)
    # -------------------------------
    # 0.2 por segmento:
    # 2 seg → 0.4
    # 3 seg → 0.6
    # 4 seg → 0.8
    # ≥5    → 1.0
    confidence = min(1.0, seg_count * 0.2)

    # Penalización si amplitud media es muy baja
    if mean_amp < 0.05:
        confidence *= 0.5
        flags.append("INST_LOW_MEAN_AMPLITUDE")

    # -------------------------------
    # 4. Salida final
    # -------------------------------
    return int(score), flags, float(round(confidence, 2))

    # -------------------------------
    # 1. Validación dura
    # -------------------------------
    if not inst_data.get("is_valid", False):
        return 0, ["INST_INVALID"], 0.0

    van = float(inst_data.get("van_index", 0.0))
    seg_count = int(inst_data.get("segment_count", 0))
    mean_amp = float(inst_data.get("mean_segment_amp_mv", 0.0))

    SAMPEN


    # ==============================================================================
# 2. VALIDACIÓN ESTADÍSTICA Y CONFIANZA
# ==============================================================================

def _validate_sampen_stats(
    motor_valid: bool,
    sigma_mv: float,
    matches_m: int,
    flags_motor: List[str]
) -> Tuple[bool, float, List[str]]:
    """
    Calcula la validez y confianza del valor de SampEn.
    """
    flags: List[str] = []

    # 1. Validez dura del motor
    if not motor_valid:
        return False, 0.0, ["SAMPEN_MOTOR_INVALID"]

    # 2. Sin coincidencias → dato matemáticamente inválido
    if matches_m <= 0:
        return False, 0.0, ["SAMPEN_NO_MATCHES"]

    confidence = 1.0

    # 3. Señal débil
    if sigma_mv < 0.05:
        confidence *= 0.7
        flags.append("SAMPEN_LOW_AMPLITUDE")

    # 4. Pocas coincidencias (inestabilidad estadística)
    if matches_m < 20:
        confidence *= 0.5
        flags.append("SAMPEN_FEW_MATCHES")

    # 5. Saturación por clip
    if "SAMPEN_CLIPPED_HIGH" in flags_motor:
        confidence *= 0.7
        flags.append("SAMPEN_CLIPPED")

    return True, float(round(confidence, 3)), flags


# ==============================================================================
# 3. BLOQUE COMPLETO PARA BRAINRULES
# ==============================================================================

def metric_sampen_block(
    sampen_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Bloque clínico completo de Entropía para BrainRules (V10).
    """
    # 1. Extraer datos del motor
    val = float(sampen_data.get("sampen", 0.0))
    sigma = float(sampen_data.get("sigma_input_mv", 0.0))
    matches = int(sampen_data.get("matches_m", 0))
    motor_valid = bool(sampen_data.get("is_valid", False))
    motor_flags = sampen_data.get("flags", [])

    # 2. Validez y confianza
    is_valid, conf, val_flags = _validate_sampen_stats(
        motor_valid, sigma, matches, motor_flags
    )

    # 3. Score
    if is_valid:
        raw_score, score_flags = score_sampen_v10(val, conf)

        # Protección del score con confianza (nunca anula por completo)
        if conf < 1.0 and raw_score != 0:
            adjusted_score = int(np.sign(raw_score) * max(1, abs(round(raw_score * conf))))
            if adjusted_score != raw_score:
                score_flags.append(f"SAMPEN_SCORE_DAMPENED_{raw_score}_TO_{adjusted_score}")
            score = adjusted_score
        else:
            score = raw_score
    else:
        score = 0
        score_flags = []

    # 4. Empaquetado final
    return {
        "sampen": round(val, 3),
        "score_sampen": int(score),
        "confidence": conf,
        "sampen_flags": motor_flags + val_flags + score_flags,
        "is_valid": is_valid,
        "metric_name": "sampen_v10"
    }

    RPM
    
    RPM >10 y <25 debe bloquear el shock



BLOQUE QRS_WIDTH



Tu integración tiene una cosa clave: QRS estrecho debe poder vetar SHOCK, salvo override TV.

Yo lo haría así, limpio:
	1.	Calculas lpm, caos, amp
	2.	Calculas qrs_block con lpm y amp_ptp_mv
	3.	Evalúas override_trampa_tv
	4.	Aplicas la lógica de veto QRS estrecho solo si NO hay override:

Regla CTO (simple y segura):
	•	Si override_trampa_tv=True → ignora cualquier penalización por QRS estrecho y eleva a “zona shock” (o fuerza SHOCK si ya estás cerca).
	•	Si override=False y qrs_score <= -2 y además score_caos < 0.7 → veto duro (NO_SHOCK o monitor).
	•	(porque QRS estrecho + poco caos = casi seguro SVT/FA rápida, no desfibrilable)

En la suma global:
	•	score_global = amp + rate + caos + resp + qrs_score
pero después aplicas:
	•	if qrs_narrow_veto and not override: score_global = min(score_global, threshold_monitor) o directamente decision="NO_SHOCK" según tu filosofía de vetos.

# =============================================================================
# REGLA (NO TABLA): OVERRIDE TRAMPA TV
# =============================================================================

def override_trampa_tv(
    lpm: Optional[float],
    qrs_width_ms: Optional[float],
    qrs_conf: Optional[float],
    lpm_thr: float = 160.0,
    qrs_thr_ms: float = 120.0,
    min_conf: float = 0.35,
) -> bool:
    """
    Override si:
      - LPM alto (TV rápida) y
      - QRS ancho (origen ventricular) y
      - confianza QRS suficiente
    """
    if lpm is None or qrs_width_ms is None or qrs_conf is None:
        return False
    if (not np.isfinite(lpm)) or (not np.isfinite(qrs_width_ms)) or (not np.isfinite(qrs_conf)):
        return False
    return (lpm > lpm_thr) and (qrs_width_ms > qrs_thr_ms) and (qrs_conf >= min_conf)


def aplicar_veto_qrs_estrecho(
    score_global: float,
    qrs_block: Dict[str, Any],
    score_caos: float,
    threshold_monitor: float = 0.0,
) -> Tuple[float, List[str]]:
    """
    Veto CTO:
      - Si QRS estrecho (-2) y caos NO alto -> limita score_global a zona no-shock/monitor.
    """
    flags: List[str] = []
    qrs_score = int(qrs_block.get("score_width", 0))
    qrs_conf = float(qrs_block.get("confidence", 0.0))
    cls = str(qrs_block.get("classification", "UNCERTAIN"))

    # solo aplicamos veto si QRS es estrecho con confianza razonable
    if qrs_score <= -2 and qrs_conf >= 0.35 and cls == "NARROW":
        # si el caos ya está alto, no vetamos con QRS (porque QRS puede ser no medible/engañoso)
        if np.isfinite(score_caos) and score_caos < 0.7:
            flags.append("QRS_NARROW_HARD_VETO_APPLIED")
            score_global = min(score_global, float(threshold_monitor))

    return float(score_global), flags


# =============================================================================
# EJEMPLO DE ENGANCHE A CEREBRO (solo la parte QRS)
# =============================================================================
# - res_freq debe dar lpm
# - res_amp debe dar amp_ptp_mv
# - res_caos debe dar score_caos e instability (si lo usas)
#
# hr_bpm = float(res_freq.get("lpm", 0.0))
# amp_ptp = float(res_amp.get("amp_ptp_mv", 0.0))
# res_qrs = bloque_qrs_width_v10(
#     ecg_window=ecg_window,
#     fs=fs_ecg,
#     lpm=hr_bpm,
#     instability=res_caos.get("instability", None),
#     score_caos=res_caos.get("score_caos", None),
#     amp_ptp_mv=amp_ptp,
# )
#
# if override_trampa_tv(hr_bpm, res_qrs["qrs_width_ms"], res_qrs["confidence"]):
#     # ignora vetos por estrecho y eleva a zona shock (tu política)
#     flags.append("TRAMPA_TV_OVERRIDE")
# else:
#     score_global, veto_flags = aplicar_veto_qrs_estrecho(score_global, res_qrs, score_caos=res_caos.get("score_caos", 0.0))
#     flags.extend(veto_flags)

BLOQUE AXIS


y te aviso de lo importante):
	•	En single-lead, esto NO es “axis” clínico (eje eléctrico real). Es un bloque de morfología: estabilidad / alternans / polimorfismo.
	•	No debe empujar SHOCK fuerte. A lo sumo apoya (polimorfismo) y el resto describe.
	•	Integra gates: si el ritmo es claramente fibrilatorio (instability alta / score_caos alto), no intentamos morfología.

    

REGLAS VETOS

0) VETOS DUROS POR SEÑAL / CALIDAD
    veto = False
    veto_reason = []

    # SQI como “reina” de la señal
    if m.sqi < 0.30:
        veto = True
        veto_reason.append("SQI<0.30 (señal inútil)")

    # Respiración extrema → artefacto grave
    if m.rpm is not None and m.rpm > 40:
        veto = True
        veto_reason.append("RPM>40 (artefacto respiratorio grave)")

    # Amplitud casi cero → asistolia / electrodo suelto
    if m.amp_ptp_mv is not None and m.amp_ptp_mv < 0.2:
        veto = True
        veto_reason.append("amp_ptp<0.2mV (asistolia/electrodo)")

    # 1) BLOQUE RITMO (df_hz + LPM)
    score_ritmo = 0

    # df_hz
    score_df = _score_df_hz(m.df_hz)
    score_ritmo += score_df
    detail["df_hz_score"] = score_df

    # LPM (usando la tabla que ya cerramos contigo)
    def _score_lpm(lpm: Optional[float]) -> int:
        if lpm is None or not math.isfinite(lpm) or lpm <= 0:
            return 0
        if lpm < 40:
            return -3      # bradicardia extrema
        elif lpm < 60:
            return -2      # bradicardia
        elif lpm < 100:
            return -1      # normal
        elif lpm < 150:
            return 0       # taqui sinusal / SVT
        elif lpm < 180:
            return +1      # zona peligrosa
        elif lpm < 250:
            return +2      # TV monomórfica típica
        else:
            return +3      # FV / TV muy rápida

    score_lpm = _score_lpm(m.lpm)
    score_ritmo += score_lpm
    detail["lpm_score"] = score_lpm

    detail["score_ritmo"] = score_ritmo

    # 2) BLOQUE MORFOLOGÍA (QRS ancho/estrecho)
    score_morf, is_vent = _score_qrs_width(m.qrs_width_ms)
    detail["score_morfologia"] = score_morf
    detail["is_ventricular_candidate"] = is_vent

    # 3) AQUÍ IRÍAN TUS OTROS BLOQUES (ENERGÍA, CAOS, VARIABILIDAD...)
    #    Por ahora ponemos 0 para que lo puedas ir rellenando.
    score_energia = 0      # spec_power_4_10 + amp_ptp_mv, etc.
    score_caos    = 0      # instability + SampEn
    score_senal   = 0      # refinando con SQI, etc.
    score_var     = 0      # SDNN, etc.

    detail["score_energia"] = score_energia
    detail["score_caos"] = score_caos
    detail["score_senal"] = score_senal
    detail["score_var"]   = score_var

    # 4) SUMA FINAL DEL CEREBRO (SOLO REGLAS)
    score_total = (
        score_ritmo +
        score_morf +
        score_energia +
        score_caos +
        score_senal +
        score_var
    )

    # 5) DECISIÓN DEL CEREBRO SIN IA
    #    (Umbrales orientativos, los podrás ajustar)
    if veto:
        decision_cerebro = "NO_SHOCK_VETO"
    else:
        if score_total >= 3:
            decision_cerebro = "SHOCK_TENDENCIA"
        elif score_total <= -2:
            decision_cerebro = "NO_SHOCK_TENDENCIA"
        else:
            decision_cerebro = "ZONA_GRIS"

    return {
        "score_total_cerebro": score_total,
        "decision_cerebro": decision_cerebro,
        "veto": veto,
        "veto_reason": veto_r

def fuse_brain_with_ia(
    cerebro_score: float,
    p_ia: float,
    sqi: float,
    rpm: float,
    permitir_shock: bool,
    veto_brain: bool,
    flags_rojas: List[str] | None = None,
    umbral_shock: float = 0.5,
) -> Tuple[str, float, Dict[str, Any]]:
    """
    Fusión de decisión:
      - CEREBRO manda (70%)
      - IA apoya (30%), con peso reducido si la señal es mala.

    Respeta:
      - veto_brain  → NO_SHOCK_VETO
      - permitir_shock=False (SQI 0.3-0.5, etc.) → NO_SHOCK aunque el score sea alto.
    """
    if flags_rojas is None:
        flags_rojas = []

    # 1) Vetos absolutos del cerebro
    if veto_brain:
        return "NO_SHOCK_VETO", 0.0, {
            "motivo": "veto_brain",
            "flags_rojas": flags_rojas,
            "cerebro_score": cerebro_score,
            "p_ia": p_ia,
        }

    # 2) Peso base
    peso_ia = 0.30
    peso_cerebro = 0.70

    # 3) Ajuste por SQI (la reina)
    if sqi is not None:
        if sqi < 0.50:
            # Señal muy mala: IA casi no cuenta
            peso_ia = 0.05
            peso_cerebro = 0.95
        elif 0.50 <= sqi < 0.70:
            # Señal dudosa
            peso_ia = 0.15
            peso_cerebro = 0.85
        # SQI>=0.70 mantenemos 70/30

    # 4) Ajuste suave por RPM muy alto (aunque ya puede haber veto en brain_score)
    if rpm is not None and rpm > 40:
        peso_ia = 0.05
        peso_cerebro = 0.95

    # 5) Combinación
    score_final = peso_cerebro * cerebro_score + peso_ia * p_ia

    # 6) Decisión
    if not permitir_shock:
        decision = "NO_SHOCK"
    else:
        decision = "SHOCK" if score_final >= umbral_shock else "NO_SHOCK"

    debug = {
        "peso_cerebro": peso_cerebro,
        "peso_ia": peso_ia,
        "cerebro_score": cerebro_score,
        "p_ia": p_ia,
        "flags_rojas": flags_rojas,
    }

    return decision, score_final, debug


    bloques finalizados pero que ya estaban incristos pero de manera independiente, mirar como reemplantar la manera de que todo encaje

    import numpy as np


    # Si spec sugiere FV pero amplitud sugiere asistolia
if (score_spec_power >= +1 and 
    score_amp_mv <= -3 and 
    conf_amp > 0.8):
    # ¡Posible falso positivo! No confiar en spec
    return {"score_energy": 0.0, "flags": ["VETO_ASISTOLIA_SUSPECTED"]}

    # Si energía sugiere FV pero morfología sugiere TV
if (energia["score_energy"] > 0.5 and
    morfologia["qrs_width_ms"] >= 120 and
    morfologia["confidence"] > 0.7):
    # Inconsistencia: ¿TV con espectro FV-like?
    # Podría ser TV polimórfica o degenerando
    activar_alerta_especial()

    # REGLA DE VETO POR RUIDO CRÍTICO + BAJA CONFIANZA GLOBAL
if (ruido["score_noise"] <= -2 and  # Ruido alto
    ruido["confidence"] > 80.0 and  # Confianza alta en medida de ruido
    score_total > 1.5):  # Pero otros bloques sugieren shock
    # ¡CONFLICTO! Ruido dice "no confíes" pero algoritmo dice "shock"
    return "UNCERTAIN_NOISE_CONFLICT"