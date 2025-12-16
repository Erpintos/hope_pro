import pintos_v10
import inspect

print("\n\n=========== DEBUG IMPORT PINTOS_V10 ===========")
print(inspect.getfile(pintos_v10))
print("=========== DEBUG SOURCE SQI ===========")
print(inspect.getsource(pintos_v10.compute_sqi_v10))
print("==============================================\n\n")

import numpy as np
from pintos_v10 import PintosV10

# ============================================================
# CONFIGURACIÓN GLOBAL DEL TEST
# ============================================================

FS = 250.0         # Hz
DURACION = 20.0    # segundos
TOL_LPM = 10.0     # tolerancia en bpm
TOL_RPM = 4.0      # tolerancia en rpm


# ============================================================
# GENERADOR: ECG GAUSSIANO (RITMO REGULAR + RESPIRACIÓN)
# ============================================================

def generar_ecg_gaussiano(
    duration_sec: float,
    fs: float,
    lpm: float,
    rpm: float,
    noise_level: float = 0.0,
):
    """
    ECG sintético:

    - Tren de pulsos gaussianos (QRS) a frecuencia LPM.
    - Modulación de amplitud a RPM (respiración).
    - Ruido blanco opcional.
    """
    t = np.arange(0, duration_sec, 1.0 / fs, dtype=np.float32)

    rr_sec = 60.0 / float(lpm)  # intervalo RR en segundos
    sigma_qrs = 0.04           # ~40 ms de ancho de QRS

    ecg = np.zeros_like(t, dtype=np.float32)

    # Pulsos tipo QRS
    beat_times = np.arange(0.0, duration_sec, rr_sec)
    for bt in beat_times:
        ecg += np.exp(-0.5 * ((t - bt) / sigma_qrs) ** 2).astype(np.float32)

    # Modulación respiratoria
    resp_hz = rpm / 60.0
    modulacion = (1.0 + 0.2 * np.sin(2.0 * np.pi * resp_hz * t)).astype(np.float32)
    ecg *= modulacion

    # Normalizar amplitud
    max_abs = np.max(np.abs(ecg)) + 1e-9
    ecg = ecg / max_abs

    # Ruido
    if noise_level > 0.0:
        ecg += np.random.normal(0.0, noise_level, size=ecg.shape).astype(np.float32)

    return t, ecg


# ============================================================
# GENERADOR: FV GRUESA SINTÉTICA
# ============================================================

def generar_fv_gruesa_sintetica(
    duration_sec: float = 10.0,
    fs: float = 250.0,
    base_freq_hz: float = 5.0,
    amp: float = 1.0,
    noise_level: float = 0.2,
):
    """
    FV gruesa sintética:

    - Suma de varios senos en banda 3–8 Hz (actividad caótica rápida).
    - No hay QRS claros.
    - Añadimos una no linealidad y ruido para aspecto irregular.
    """
    t = np.arange(0, duration_sec, 1.0 / fs, dtype=np.float32)

    frecs = [
        base_freq_hz * 0.8,
        base_freq_hz,
        base_freq_hz * 1.3,
    ]

    señal = np.zeros_like(t, dtype=np.float32)
    for f in frecs:
        fase = 2.0 * np.pi * np.random.rand()
        señal += np.sin(2.0 * np.pi * f * t + fase).astype(np.float32)

    # No linealidad para que no sea sinus puro
    señal = np.tanh(señal)

    # Normalizar
    señal = señal / (np.max(np.abs(señal)) + 1e-9) * amp

    # Ruido
    if noise_level > 0.0:
        señal += np.random.normal(0.0, noise_level, size=señal.shape).astype(np.float32)

    return t, señal


# ============================================================
# TEST GENÉRICO DE ESCENARIO "RITMO + RESPIRACIÓN"
# ============================================================

def test_escenario(
    fs: float,
    lpm_target: float,
    rpm_target: float,
    noise_level: float,
    label: str,
):
    print("\n" + "=" * 60)
    print(f"ESCENARIO: {label}")
    print("=" * 60)

    print(
        f"- Generando ECG sintético: {lpm_target:.1f} LPM, "
        f"{rpm_target:.1f} RPM, ruido={noise_level:.2f} ..."
    )
    t, ecg = generar_ecg_gaussiano(
        duration_sec=DURACION,
        fs=fs,
        lpm=lpm_target,
        rpm=rpm_target,
        noise_level=noise_level,
    )

    motor = PintosV10(fs=fs)
    res = motor.compute_all(ecg)

    lpm_block = res["lpm"]
    edr_block = res["edr"]
    sqi_block = res["sqi"]
    spec_block = res["spec"]
    sampen_block = res["sampen"]

    lpm_calc = lpm_block.get("lpm", 0.0)
    lpm_conf = lpm_block.get("confidence", 0.0)
    lpm_valid = lpm_block.get("is_valid", False)

    rpm_calc = edr_block.get("rpm", 0.0)
    rpm_conf = edr_block.get("edr_confidence", 0.0)
    rpm_valid = edr_block.get("is_valid", False)

    sqi = sqi_block.get("sqi", 0.0)
    sqi_valid = sqi_block.get("is_valid", False)

    spec_4_10 = spec_block.get("spec_power_4_10", 0.0)
    spec_valid = spec_block.get("is_valid_spec", False)

    sampen = sampen_block.get("sampen", 0.0)

    error_lpm = abs(lpm_calc - lpm_target)
    error_rpm = abs(rpm_calc - rpm_target)

    print("\n--- RESULTADOS DEL MOTOR ---")
    print(f"LPM calculado: {lpm_calc:.1f}  | Esperado: {lpm_target:.1f}  | conf={lpm_conf:.2f} | is_valid={lpm_valid}")
    print(f"RPM calculado: {rpm_calc:.1f}  | Esperado: {rpm_target:.1f}  | conf={rpm_conf:.2f} | is_valid={rpm_valid}")
    print(f"SQI: {sqi:.2f} | is_valid={sqi_valid}")
    print(f"Spec 4–10 Hz: {spec_4_10:.1f} % | is_valid={spec_valid}")
    print(f"SampEn: {sampen:.2f}")

    print("\n--- DIAGNÓSTICO ---")
    if error_lpm <= TOL_LPM:
        print(f"✅ LPM dentro de tolerancia (error={error_lpm:.1f} bpm)")
    else:
        print(f"❌ LPM FUERA de tolerancia (error={error_lpm:.1f} bpm)")

    if error_rpm <= TOL_RPM:
        print(f"✅ RPM dentro de tolerancia (error={error_rpm:.1f} rpm)")
    else:
        print(f"⚠️ RPM desviada (error={error_rpm:.1f} rpm)")

    if sqi >= 0.8:
        print("✅ SQI alto (>0.8)")
    elif sqi >= 0.5:
        print("⚠️ SQI medio (0.5–0.8)")
    else:
        print("❌ SQI bajo (<0.5)")

    if spec_valid:
        print("✅ SPEC válido")
    else:
        print("❌ SPEC inválido")

    # Validez global (según motor)
    global_valid = res.get("global_valid", None)

    # Versión local de "sqi potable"
    sqi_is_potable = bool(sqi_valid and sqi >= 0.4)

    print("\n--- VALIDEZ GLOBAL ---")
    print(f"SQI potable: {sqi_is_potable}")
    print(f"global_valid: {global_valid}")
    print(f"Flags LPM: {lpm_block.get('flags', [])}")
    print(f"Flags SQI: {sqi_block.get('flags', [])}")


# ============================================================
# TEST ESPECÍFICO: FV GRUESA
# ============================================================

def test_escenario_fv(fs: float = 250.0):
    print("\n" + "=" * 60)
    print("ESCENARIO: FV GRUESA SINTÉTICA")
    print("=" * 60)

    duration = 10.0
    base_freq_hz = 5.0
    noise_level = 0.2

    print(f"- Generando FV gruesa: base {base_freq_hz} Hz, ruido={noise_level:.2f} ...")
    t, ecg = generar_fv_gruesa_sintetica(
        duration_sec=duration,
        fs=fs,
        base_freq_hz=base_freq_hz,
        amp=1.0,
        noise_level=noise_level,
    )

    motor = PintosV10(fs=fs)
    res = motor.compute_all(ecg)

    lpm_block = res["lpm"]
    sqi_block = res["sqi"]
    spec_block = res["spec"]
    sampen_block = res["sampen"]

    lpm_calc = lpm_block.get("lpm", 0.0)
    lpm_valid = lpm_block.get("is_valid", False)

    sqi = sqi_block.get("sqi", 0.0)
    sqi_valid = sqi_block.get("is_valid", False)

    spec_4_10 = spec_block.get("spec_power_4_10", 0.0)
    spec_valid = spec_block.get("is_valid_spec", False)

    sampen = sampen_block.get("sampen", 0.0)

    global_valid = res.get("global_valid", None)

    print("\n--- RESULTADOS FV ---")
    print(f"LPM calculado: {lpm_calc:.1f} | is_valid={lpm_valid}")
    print(f"SQI: {sqi:.2f} | is_valid={sqi_valid}")
    print(f"Spec 4–10 Hz: {spec_4_10:.1f} % | is_valid={spec_valid}")
    print(f"SampEn: {sampen:.2f}")
    print(f"global_valid: {global_valid}")
    print(f"Flags LPM: {lpm_block.get('flags', [])}")
    print(f"Flags SQI: {sqi_block.get('flags', [])}")


# ============================================================
# MAIN
# ============================================================

def test_motor_pintos_v10():
    print("=== INICIANDO TEST PINTOS V10 (GAUSSIAN ECG) ===")

    fs = FS

    # Escenario 1: 80 / 15 limpio
    test_escenario(
        fs=fs,
        lpm_target=80.0,
        rpm_target=15.0,
        noise_level=0.02,
        label="LIMPIO 80 LPM / 15 RPM",
    )

    # Escenario 2: 80 / 15 ruidoso
    test_escenario(
        fs=fs,
        lpm_target=80.0,
        rpm_target=15.0,
        noise_level=0.10,
        label="RUIDOSO 80 LPM / 15 RPM",
    )

    # Escenario 3: 140 / 20 limpio
    test_escenario(
        fs=fs,
        lpm_target=140.0,
        rpm_target=20.0,
        noise_level=0.02,
        label="LIMPIO 140 LPM / 20 RPM",
    )

    print("\n" + "=" * 60)
    print("RESUMEN GLOBAL (SOLO ERRORES NUMÉRICOS)")
    print("=" * 60)
    print("Mira arriba cada bloque para ver cómo responde el motor en limpio vs ruido.")
    print("Si en ruido LPM se marca inválido y/o global_valid=False, el motor está bien blindado.")

    # Escenario adicional: FV gruesa
    test_escenario_fv(fs=fs)


if __name__ == "__main__":
    test_motor_pintos_v10()
