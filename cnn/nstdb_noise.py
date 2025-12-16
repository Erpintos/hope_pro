# cnn/nstdb_noise.py

from pathlib import Path
import numpy as np
import wfdb


def _load_record_signal(rec_path: Path) -> np.ndarray:
    rec = wfdb.rdrecord(str(rec_path.with_suffix("")))
    sig = rec.p_signal[:, 0].astype(float)  # primer canal
    sig = sig - np.mean(sig)
    return sig


def load_nstdb_bank(base_dir: str | Path) -> dict:
    """
    Carga las tres señales de ruido de NSTDB:
      - em (electrode motion)
      - ma (muscle artifact)
      - bw (baseline wander)

    base_dir debería apuntar a la carpeta donde están los .dat, por ej:
      /Users/.../physionet.org/files/nstdb/1.0.0
    """
    base = Path(base_dir)

    bank = {}
    for rec_name in ["em", "ma", "bw"]:
        rec_dat = base / f"{rec_name}.dat"
        if not rec_dat.exists():
            print(f"⚠️ No se encontró {rec_dat}, se omite {rec_name}.")
            continue
        print(f"📂 Cargando ruido NSTDB: {rec_name} desde {rec_dat}")
        bank[rec_name] = _load_record_signal(rec_dat)

    if not bank:
        raise RuntimeError(f"No se pudo cargar ningún ruido NSTDB desde {base}")

    print(f"✅ Banco NSTDB cargado: {list(bank.keys())}")
    return bank


def sample_nstdb_noise(
    bank: dict,
    length: int,
    snr_db: float,
) -> np.ndarray:
    """
    Devuelve un vector de 'length' muestras de ruido NSTDB
    escalado al SNR deseado (en dB) respecto a una señal de varianza 1.

    SNR = 10 * log10( P_signal / P_noise )
    Aquí asumimos P_signal ≈ 1 (tras normalizar la señal de ECG).
    """
    if not bank:
        raise ValueError("Banco NSTDB vacío.")

    # Elige aleatoriamente uno de los ruidos: em, ma o bw
    key = np.random.choice(list(bank.keys()))
    base_noise = bank[key]

    if base_noise.size < length:
        # Azuleamos el ruido si hace falta
        reps = int(np.ceil(length / base_noise.size))
        base_noise = np.tile(base_noise, reps)

    noise = base_noise[:length].astype(float)
    noise = noise - np.mean(noise)

    # Fijamos potencia ~1
    p_noise = np.mean(noise ** 2) + 1e-12
    noise = noise / np.sqrt(p_noise)

    # SNR deseado: P_signal = 1, P_noise = 10^(-SNR/10)
    p_noise_target = 10.0 ** (-snr_db / 10.0)
    scale = np.sqrt(p_noise_target)
    noise = noise * scale

    return noise.astype(np.float32)