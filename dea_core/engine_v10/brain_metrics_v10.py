# dea_core/engine_v10/brain_metrics_v10.py
from __future__ import annotations
from typing import Dict, Any, Optional
import numpy as np

# Importamos tu motor potente
from dea_core.engine_v10.pintos_v10 import compute_metrics_v10

def compute_brain_metrics_v10(
    w: np.ndarray, 
    fs: float, 
    rr_ms: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    ADAPTADOR CORREGIDO (V42):
    Conecta el motor de señal PINTOS V10 (física dura) con el 
    Cerebro de Reglas V10 (lógica clínica).
    
    CAMBIOS V42: 
    - Ahora SÍ devuelve 'peaks_indices' y 'rr_intervals' al cerebro.
    """
    
    # 1. Llamada al motor PINTOS V10
    # Este motor devuelve un diccionario anidado con 'lpm', 'sqi', etc.
    raw_results = compute_metrics_v10(w, fs)
    
    # 2. Aplanado y Mapeo de Nombres (Mapping)
    # El Core espera claves planas como 'df_hz', 'spec_power_4_10', etc.
    
    # Extraemos sub-diccionarios
    r_lpm = raw_results.get("lpm", {})
    r_sqi = raw_results.get("sqi", {})
    r_df  = raw_results.get("df_hz", {})
    r_spec= raw_results.get("spec", {})
    r_amp = raw_results.get("amp", {})
    r_inst= raw_results.get("instability", {})
    r_samp= raw_results.get("sampen", {})
    r_edr = raw_results.get("edr", {})
    
    # Calculamos Coherencia aquí (lógica auxiliar de backup)
    lpm_val = float(r_lpm.get("lpm", 0.0))
    df_val  = float(r_df.get("df_hz", 0.0))
    
    # Cálculo simple de coherencia espectral vs ritmo
    lpm_hz = lpm_val / 60.0
    coh_diff = abs(df_val - lpm_hz) if (lpm_val > 0 and df_val > 0) else 999.0
    
    # Ratio coherencia (1.0 = perfecto, 0.0 = terrible)
    coh_ratio = 1.0 - min(coh_diff, 1.0)
    # Incoherente si se alejan más de 1.5 Hz
    coh_incoherent = coh_diff > 1.5

    # 3. Retorno Final (Ahora COMPLETO)
    return {
        # Ritmo y Picos (CRUCIAL PARA V43)
        "lpm": lpm_val,
        "peaks_indices": r_lpm.get("r_peaks", []),   # <--- RESUCITADO
        "rr_intervals": r_lpm.get("rr_ms", []),      # <--- RESUCITADO
        
        # Espectro
        "df_hz": df_val,
        "spec_power_4_10": float(r_spec.get("spec_power_4_10", 0.0)),
        
        # Amplitud / Estabilidad
        "amp_ptp_mv": float(r_amp.get("amp_ptp_mv", 0.0)),
        "instability": float(r_inst.get("instability", 0.0)),
        "sampen": float(r_samp.get("sampen", 0.0)),
        
        # Calidad
        "sqi": float(r_sqi.get("sqi", 0.0)),
        
        # Respiración
        "resp_rate_edr": float(r_edr.get("edr_freq", 0.0)),
        
        # Métricas derivadas
        "coherence_ratio": float(coh_ratio),
        "is_incoherent": bool(coh_incoherent),
        
        # Debug/Raw
        "raw_engine": raw_results
    }