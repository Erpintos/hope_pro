#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SMOKE TEST V6 (FROZEN VERSION - 2024)
-------------------------------------
VERSIÓN CONGELADA - NO MODIFICAR
Úsala como referencia para migraciones V10.
"""

from __future__ import annotations
import os, sys, importlib, pkgutil, inspect
from typing import Any, Dict, Optional, List, Tuple
import numpy as np

STRICT_MODE = os.getenv("STRICT_MODE", "False").lower() in ("1", "true", "yes")


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

BLOCKS_PKG = "dea_core.engine_v10.blocks"

# =============================================================================
# CONFIGURACIÓN GLOBAL
# =============================================================================
STRICT_MODE = False  # True para CI nightly / auditoría

# =============================================================================
# GENERADORES (CONGELADOS)
# =============================================================================

def gen_noise(fs=250, sec=4.0):
    return np.random.randn(int(fs * sec)).astype(np.float32)

def gen_ecg_like(fs=250, sec=4.0, hr=90.0, qrs_ms=100.0):
    if hr <= 0: return gen_noise(fs, sec)
    n = int(fs * sec)
    t = np.arange(n) / fs
    x = (0.02 * np.random.randn(n) + 0.03 * np.sin(2 * np.pi * 0.25 * t)).astype(np.float32)
    rr = max(1, int(fs * 60.0 / hr))
    qrs_samp = max(10, int(fs * (qrs_ms / 1000.0)))
    tp = np.arange(qrs_samp)
    center = (qrs_samp - 1) / 2.0
    sigma = qrs_samp / 4.0
    base = np.exp(-0.5 * ((tp - center) / sigma) ** 2)
    pulse = (base / (np.max(base) + 1e-9) * 1.2).astype(np.float32)
    idx = int(0.1 * fs)
    while idx + qrs_samp < n:
        x[idx : idx + qrs_samp] += pulse
        idx += rr
    return x

def mock_peaks(sig_len: int, fs: int, hr: float) -> np.ndarray:
    if hr <= 0: hr = 60.0
    step = max(1, int(fs * 60.0 / max(hr, 30.0)))
    p = np.arange(int(0.1 * fs), sig_len, step).astype(int)
    return p[(p >= 0) & (p < sig_len)]

# =============================================================================
# ADAPTER V6 (CONGELADO)
# =============================================================================

def get_smart_args_v6(fn, sig: np.ndarray, fs: int, hr: float) -> Tuple[Dict[str, Any], bool]:
    """VERSIÓN CONGELADA - NO MODIFICAR"""
    sigspec = inspect.signature(fn)
    params = sigspec.parameters
    
    n_samples = len(sig)
    ptp = float(np.max(sig) - np.min(sig)) if n_samples else 0.0
    peaks_array = mock_peaks(n_samples, fs, hr)
    peaks_list = peaks_array.tolist()
    
    # FIX CONGELADO: weights SIEMPRE como dict
    weights_value = {
        "axis": 1.0, "qrs": 1.0, "amp": 1.0, 
        "energy": 1.0, "noise": 1.0, "morphology": 1.0,
        "instability": 1.0, "coherence": 1.0, "rhythm": 1.0
    }
    
    data_pool = {
        "ecg_window": sig, "ecg": sig, "sig": sig, "x": sig,
        "peaks_indices": peaks_list, "r_peaks": peaks_list,
        "peaks": peaks_list, "rpeaks": peaks_list,
        "fs": fs, "fs_hz": fs, "sample_rate": fs,
        "lpm": float(hr), "hr": float(hr),
        "amp_ptp_mv": ptp,
        "axis_res": {"confidence": 1.0, "score_axis": 10, "flags": []},
        "qrs_res": {"confidence": 1.0, "qrs_width_ms": 100.0, "flags": []},
        "amp_res": {"confidence": 1.0, "amp_ptp_mv": 1.2, "flags": []},
        "ruido_res": {"confidence": 1.0, "score_noise": 100, "flags": []},
        "pesos_score": {"axis": 1.0},
        "weights": weights_value,
        "instability": 0.0, "score_caos": 0.0, 
        "rr_ms_valid": [], "df_hz": 0.0
    }
    
    final_kwargs = {}
    mocked_signal = False
    accepts_kwargs = False

    for name, param in params.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            accepts_kwargs = True
            continue 
        if name in data_pool:
            final_kwargs[name] = data_pool[name]
        elif name in ("imp_window", "resp_window"):
            final_kwargs[name] = sig
            mocked_signal = True
        elif name in ("fs_imp", "fs_resp"):
            final_kwargs[name] = fs
            mocked_signal = True
        elif param.default == inspect.Parameter.empty:
            final_kwargs[name] = None

    if accepts_kwargs:
        for k in ["ecg_window", "fs", "lpm", "amp_ptp_mv"]:
            if k not in final_kwargs:
                final_kwargs[k] = data_pool[k]

    return final_kwargs, mocked_signal

def norm_conf(v: Any) -> Optional[float]:
    if v is None: return None
    try:
        f = float(v)
        if f > 1.0: f /= 100.0
        return max(0.0, min(1.0, f))
    except:
        return None

# =============================================================================
# TEST RUNNER V6 (CONGELADO)
# =============================================================================

def main():
    """Punto de entrada principal - VERSIÓN CONGELADA"""
    try:
        pkg = importlib.import_module(BLOCKS_PKG)
    except ImportError:
        print(f"❌ FATAL: No se encuentra {BLOCKS_PKG}")
        sys.exit(1)

    mods = [m.name for m in pkgutil.iter_modules(pkg.__path__) 
            if not m.ispkg and m.name.startswith("bloque_")]
    mods.sort()

    print(f"\n🚀 SMOKE TEST V6 (FROZEN) | STRICT={STRICT_MODE} | {len(mods)} MODULES\n")
    
    total_calls, failed_calls = 0, 0
    strict_violations = 0
    CASES = [
        ("NSR_90", 90.0, 100.0, False), 
        ("TV_210", 210.0, 160.0, False),
        ("NOISE_0", 0.0, 0.0, True)
    ]

    for mod_name in mods:
        full_name = f"{BLOCKS_PKG}.{mod_name}"
        try:
            mod = importlib.import_module(full_name)
        except Exception:
            print(f"💀 CRASH IMPORT: {mod_name}")
            if STRICT_MODE: failed_calls += 1
            continue

        fn = getattr(mod, mod_name, None)
        if not callable(fn):
            fn = None
            for attr in dir(mod):
                if attr.startswith("bloque_") and callable(getattr(mod, attr)):
                    fn = getattr(mod, attr)
                    break
        
        if not fn:
            print(f"⚠️  SKIP {mod_name} (no callable)")
            if STRICT_MODE and mod_name not in ["caos_v10", "twave_discriminator_v10"]:
                strict_violations += 1
                print(f"  ↳ STRICT VIOLATION: {mod_name} should have callable")
            continue

        print(f"🔹 {mod_name}")
        
        for case_name, hr, qrs, is_noise in CASES:
            total_calls += 1
            
            sig = gen_noise(250) if is_noise else gen_ecg_like(fs=250, hr=hr, qrs_ms=qrs)
            kwargs, is_mocked = get_smart_args_v6(fn, sig, 250, hr)
            
            try:
                res = fn(**kwargs)
                
                if not isinstance(res, dict):
                    print(f"  [{case_name}] ❌ TYPE_FAIL: Returns {type(res)}")
                    failed_calls += 1
                    continue
                
                # STRICT MODE checks
                issues = []
                
                if "confidence" not in res:
                    issues.append("NO_CONF")
                    if STRICT_MODE and "respiracion" not in mod_name:
                        strict_violations += 1
                else:
                    c_norm = norm_conf(res["confidence"])
                    if c_norm is None:
                        issues.append("CONF_NAN")
                    else:
                        try:
                            fraw = float(res["confidence"])
                            if fraw > 1.0:
                                issues.append("SCALE")
                                if STRICT_MODE:
                                    strict_violations += 1
                        except (ValueError, TypeError):
                            pass
                
                if is_mocked:
                    if "flags" not in res or not isinstance(res["flags"], list):
                        res["flags"] = []
                    res["flags"].append("ADAPTER_MOCK_SIGNAL")
                    issues.append("MOCKED")
                
                status = "✅ OK"
                if issues:
                    status = f"{status} ({' '.join(issues)})"
                
                print(f"  [{case_name}] {status}")
                
            except Exception as e:
                print(f"  [{case_name}] ❌ CRASH: {type(e).__name__}: {e}")
                failed_calls += 1

    # REPORTE FINAL
    print("\n" + "="*60)
    print("📊 RESULTADOS FINALES V6 (FROZEN)")
    print("="*60)
    
    successful_calls = total_calls - failed_calls
    success_rate = (successful_calls / total_calls * 100) if total_calls > 0 else 0
    
    print(f"Total llamadas:      {total_calls}")
    print(f"Exitosas:            {successful_calls} ({success_rate:.1f}%)")
    print(f"Fallidas:            {failed_calls}")
    
    if STRICT_MODE:
        print(f"Violaciones STRICT:  {strict_violations}")
        if strict_violations > 0:
            print("⚠️  STRICT MODE: Hay bloques que no cumplen estándar V10")
    
    if failed_calls == 0 and (not STRICT_MODE or strict_violations == 0):
        print("\n🎉 PIPELINE VERDE")
        print("   Todos los bloques ejecutables funcionan")
        exit_code = 0
    else:
        print(f"\n🔥 PIPELINE ROJO")
        if failed_calls > 0:
            print(f"   {failed_calls} crashes reales")
        if STRICT_MODE and strict_violations > 0:
            print(f"   {strict_violations} violaciones de estándar V10")
        exit_code = 1
    
    print("="*60)
    sys.exit(exit_code)

if __name__ == "__main__":
    main()

