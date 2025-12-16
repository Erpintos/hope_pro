#!/usr/bin/env python3
import numpy as np

from pintos_v10 import compute_edr_v10

# ==============================================================================
# TEST SINTÉTICO – EDR / RPM – Pintos V10
# ==============================================================================

FS = 250.0  # Hz
DUR_SEC = 40.0  # duración base para la mayoría de los tests


def print_header():
    print("\n" + "=" * 80)
    print("TEST SINTÉTICO – EDR / RPM – Pintos V10")
    print("=" * 80)


def print_case_title(title: str):
    print("-" * 80)
    print(f"Caso: {title}")
    print("-" * 80)


def print_result(res: dict):
    print(f"rpm               : {res.get('rpm', 0.0):.1f}")
    print(f"edr_confidence    : {res.get('edr_confidence', 0.0):.3f}")
    print(f"resp_energy       : {res.get('resp_energy', 0.0):.3e}")
    print(f"spectral_purity   : {res.get('spectral_purity', 0.0):.3f}")
    print(f"spectral_snr      : {res.get('spectral_snr', 0.0):.2f}")
    print(f"n_beats_used      : {res.get('n_beats_used', 0)}")
    print(f"is_valid          : {res.get('is_valid', False)}")
    print(f"flags             : {', '.join(res.get('flags', [])) or '-'}")
    print()


def make_time(dur_sec=DUR_SEC, fs=FS):
    n = int(dur_sec * fs)
    return np.arange(n, dtype=float) / fs


def case1_flat_signal():
    """Señal completamente plana -> NO debe poder estimar EDR."""
    t = make_time(dur_sec=20.0)  # 20 s de señal plana
    ecg = np.zeros_like(t, dtype=float)
    res = compute_edr_v10(ecg, FS)
    print_case_title("1) Señal plana (0 mV)")
    print(f"n_samples          : {ecg.size}")
    print(f"duración ventana(s): {ecg.size / FS:.3f}")
    print_result(res)


def case2_ecg_regular_con_resp_lenta():
    """
    ECG simplificado (onda “QRS” repetitiva) con modulación respiratoria lenta (~12 rpm).
    Respiración ~ 0.2 Hz => ~12 respiraciones/min.
    """
    t = make_time(dur_sec=40.0)
    # “QRS” sintético como tren de senos de alta frecuencia
    hr_bpm = 60.0
    hr_hz = hr_bpm / 60.0
    ecg_base = 0.8 * np.sin(2 * np.pi * hr_hz * t)

    # Modulación respiratoria en la amplitud (0.2 Hz ~ 12 rpm)
    resp_hz = 0.20
    resp_mod = 1.0 + 0.3 * np.sin(2 * np.pi * resp_hz * t)

    ecg = ecg_base * resp_mod
    res = compute_edr_v10(ecg, FS)
    print_case_title("2) ECG regular con respiración lenta (~12 rpm)")
    print(f"n_samples          : {ecg.size}")
    print(f"duración ventana(s): {ecg.size / FS:.3f}")
    print(f"Resp target (rpm)  : {resp_hz * 60:.1f}")
    print_result(res)


def case3_ecg_regular_con_resp_rapida():
    """
    ECG simplificado con respiración algo más rápida (~24 rpm).
    Respiración ~ 0.4 Hz => ~24 respiraciones/min.
    """
    t = make_time(dur_sec=40.0)
    hr_bpm = 70.0
    hr_hz = hr_bpm / 60.0
    ecg_base = 0.8 * np.sin(2 * np.pi * hr_hz * t)

    resp_hz = 0.40  # ~24 rpm
    resp_mod = 1.0 + 0.3 * np.sin(2 * np.pi * resp_hz * t)

    ecg = ecg_base * resp_mod
    res = compute_edr_v10(ecg, FS)
    print_case_title("3) ECG regular con respiración más rápida (~24 rpm)")
    print(f"n_samples          : {ecg.size}")
    print(f"duración ventana(s): {ecg.size / FS:.3f}")
    print(f"Resp target (rpm)  : {resp_hz * 60:.1f}")
    print_result(res)


def case4_ecg_con_resp_y_ruido():
    """
    ECG + respiración + ruido blanco moderado.
    Debe seguir encontrando un pico respiratorio razonable con confianza intermedia.
    """
    t = make_time(dur_sec=40.0)
    hr_bpm = 65.0
    hr_hz = hr_bpm / 60.0
    ecg_base = 0.8 * np.sin(2 * np.pi * hr_hz * t)

    resp_hz = 0.25  # ~15 rpm
    resp_mod = 1.0 + 0.4 * np.sin(2 * np.pi * resp_hz * t)

    noise = 0.1 * np.random.randn(t.size)

    ecg = ecg_base * resp_mod + noise
    res = compute_edr_v10(ecg, FS)
    print_case_title("4) ECG con respiración (~15 rpm) + ruido moderado")
    print(f"n_samples          : {ecg.size}")
    print(f"duración ventana(s): {ecg.size / FS:.3f}")
    print(f"Resp target (rpm)  : {resp_hz * 60:.1f}")
    print_result(res)


def case5_pocos_latidos():
    """
    Ventana con pocos latidos efectivos:
    -> probar que EDR_NOT_ENOUGH_BEATS / EDR_INVALID saltan y no da un RPM confiable.
    """
    dur = 6.0  # ventana corta y frecuencia cardiaca baja
    t = make_time(dur_sec=dur)
    hr_bpm = 40.0
    hr_hz = hr_bpm / 60.0
    ecg = 0.8 * np.sin(2 * np.pi * hr_hz * t)

    res = compute_edr_v10(ecg, FS)
    print_case_title("5) Muy pocos latidos detectables (baja HR + ventana corta)")
    print(f"n_samples          : {ecg.size}")
    print(f"duración ventana(s): {ecg.size / FS:.3f}")
    print_result(res)


def main():
    np.random.seed(27)
    print_header()
    case1_flat_signal()
    case2_ecg_regular_con_resp_lenta()
    case3_ecg_regular_con_resp_rapida()
    case4_ecg_con_resp_y_ruido()
    case5_pocos_latidos()
    print("=" * 80)
    print("FIN – TEST SINTÉTICO EDR / RPM – Pintos V10")
    print("=" * 80)


if __name__ == "__main__":
    main()