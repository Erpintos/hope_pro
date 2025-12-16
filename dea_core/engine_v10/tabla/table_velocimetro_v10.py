# ============================================================
# TABLA VELOCÍMETRO V10 (SEMÁFORO CLÍNICO POR LPM)
# ============================================================

import numpy as np
from typing import Tuple

def tabla_velocimetro_v10(lpm: float) -> Tuple[int, str, str]:
    """
    Devuelve:
      score_rate: int  (-3..+3)
      zone: str        (etiqueta corta para logs)
      interpretation: str (frase breve)

    Tabla:
      < 40      -> -3  ASISTOLIA/BRADI EXTREMA
      40–59     -> -2  BRADICARDIA
      60–99     -> -1  NORMAL
      100–134   ->  0  TAQUI SINUSAL / SVT leve
      135–169   -> +1  AMARILLA (zona gris)
      170–249   -> +2  ROJA (peligro)
      >= 250    -> +3  ROJA_EXTREMA
    """
    if lpm is None or not np.isfinite(lpm) or lpm <= 0:
        return 0, "DESCONOCIDA", "LPM inválido o no disponible."

    v = float(lpm)

    if v < 40.0:
        return -3, "ASISTOLIA_EXTREMA", "Frecuencia extremadamente baja. No shockable."
    elif v < 60.0:
        return -2, "BRADICARDIA", "Bradicardia significativa. No shockable."
    elif v < 100.0:
        return -1, "NORMAL", "Rango normal. Muy improbable shock."
    elif v < 135.0:
        return 0, "TAQUI_SINUSAL", "Taquicardia leve/moderada. Evaluar otros bloques."
    elif v < 170.0:
        return +1, "AMARILLA_GRIS", "Zona gris: SVT rápida vs TV lenta. Requiere morfología/caos."
    elif v < 250.0:
        return +2, "ROJA_PELIGROSA", "Alta sospecha de ritmo ventricular. Preparar evaluación urgente."
    else:
        return +3, "ROJA_EXTREMA", "Extremo: FV/TV muy rápida probable. Urgencia máxima."