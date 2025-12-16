import numpy as np
from pintos_v10 import compute_df_hz_v10

# ---------------------------------------------------------
# Parámetros generales
# ---------------------------------------------------------
FS = 360.0
WIN_SEC = 4.0
N = int(FS * WIN_SEC)
t = np.arange(N) / FS


def make_clean_single_peak(f_hz: float, amplitude: float = 1.0):
    """Señal senoidal pura -> debería dar clean_single_peak + strong."""
    return amplitude * np.sin(2 * np.pi * f_hz * t)


def make_multi_peak_structured(f1: float = 2.0, f2: float = 4.0, f3: float = 6.0):
    """Señal con varios armónicos claros -> structured_multi_peak."""
    sig = (
        1.0 * np.sin(2 * np.pi * f1 * t) +
        0.6 * np.sin(2 * np.pi * f2 * t) +
        0.4 * np.sin(2 * np.pi * f3 * t)
    )
    return sig


def make_noisy_single_peak(f_hz: float = 5.0, snr_db: float = 0.0):
    """
    Seno + ruido blanco gaussiano.
    snr_db ~ 0 dB -> potencia señal ≈ potencia ruido.
    """
    sig = np.sin(2 * np.pi * f_hz * t)
    # Potencia de la señal
    p_sig = np.mean(sig ** 2)
    # Relación señal/ruido deseada
    snr_lin = 10 ** (snr_db / 10.0)
    p_noise = p_sig / snr_lin
    noise = np.random.normal(0.0, np.sqrt(p_noise), size=sig.shape)
    return sig + noise


def make_flat_noise():
    """Ruido blanco puro -> debería salir invalid / noisy_or_uncertain."""
    return np.random.normal(0.0, 1.0, size=t.shape)


def make_nsr_like(f_bpm: float = 72.0):
    """
    NSR sintético muy cutre: tren de pulsos tipo QRS a ~72 lpm (1.2 Hz).
    No es ECG real, pero genera muchos armónicos.
    """
    f_hz = f_bpm / 60.0
    base = np.sin(2 * np.pi * f_hz * t)
    # Pulsos (rectangulares)
    pulses = (base > 0).astype(float)
    # Le damos un poquito de forma de QRS (filtrado tosco)
    qrs_like = np.convolve(pulses, np.array([0.0, 1.0, 0.0, -0.5, 0.0]), mode="same")
    return qrs_like


def run_case(name: str, signal: np.ndarray):
    res = compute_df_hz_v10(signal, FS)

    print(f"\n=== CASO: {name} ===")
    print(f"type(res)      : {type(res)}")
    print(f"res           : {res}")

    if not isinstance(res, dict):
        print("⚠ compute_df_hz_v10 NO devolvió un dict. Abortando caso.\n")
        return

    print(f"df_hz          : {res['df_hz']:.2f} Hz")
    print(f"df_confidence  : {res['df_confidence']:.2f}")
    print(f"df_rel_power   : {res['df_rel_power']:.2f}")
    print(f"peak_width_hz  : {res['peak_width_hz']:.2f}")
    print(f"spectral_flat  : {res['spectral_flatness']:.3f}")
    print(f"is_valid_df    : {res['is_valid_df']}")
    print(f"df_tag         : {res.get('df_tag', 'N/A')}")
    print(f"df_strength    : {res.get('df_strength', 'N/A')}")
    print(f"flags          : {res['flags']}")

def main():
    np.random.seed(27)  # Para reproducibilidad mínima

    # 1) Seno puro a 5 Hz
    sig_clean_5hz = make_clean_single_peak(5.0)
    run_case("SENO PURO 5 Hz (single peak limpio)", sig_clean_5hz)

    # 2) Multi-picos estructurados (2 + 4 + 6 Hz)
    sig_multi = make_multi_peak_structured()
    run_case("MULTI-PEAK ESTRUCTURADO (2, 4, 6 Hz)", sig_multi)

    # 3) Seno 5 Hz con ruido 0 dB
    sig_noisy_5hz = make_noisy_single_peak(5.0, snr_db=0.0)
    run_case("SENO 5 Hz + RUIDO (SNR 0 dB)", sig_noisy_5hz)

    # 4) Ruido plano
    sig_noise = make_flat_noise()
    run_case("RUIDO BLANCO PURO", sig_noise)

    # 5) NSR sintético “cutre” a 72 lpm
    sig_nsr = make_nsr_like(72.0)
    run_case("NSR SINTÉTICO 72 lpm (tren de QRS)", sig_nsr)


if __name__ == "__main__":
    main()