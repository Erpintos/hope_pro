#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import wfdb

from dea_core.engine_v7.brain import PintosBrain
from dea_core.engine_v8.rules import V8Inputs, pintos_v8_decision

# ---------- ROOT & PATH ----------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Directorios posibles de Physionet (ajusta si hace falta)
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro"),
]


def load_physionet_record(db: str, rec: str):
    """
    Carga un registro de Physionet (rdsamp) devolviendo:
        sig: np.ndarray (N, canales)
        fs : float
    """
    last_err = None
    for base in PHYSIONET_DIRS:
        rec_path = base / db / rec
        try:
            sig, fields = wfdb.rdsamp(str(rec_path))
            # fs puede venir como atributo o en el dict
            fs = getattr(fields, "fs", None)
            if fs is None:
                fs = float(fields.get("fs"))
            return sig.astype(np.float32), float(fs)
        except Exception as e:
            last_err = e
            continue

    raise FileNotFoundError(
        f"No encuentro {db}/{rec} en PHYSIONET_DIRS. Último error: {last_err}"
    )


def compute_df_and_power(sig: np.ndarray, fs: float) -> tuple[float, float]:
    """
    Frecuencia dominante (Hz) y potencia relativa en 4–10 Hz.
    Señal 1D ya en 250 Hz (o similar).
    """
    sig = np.asarray(sig, dtype=np.float32).flatten()
    n = len(sig)
    if n < 8:
        return 0.0, 0.0

    # FFT
    fft = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag2 = np.abs(fft) ** 2

    total_power = float(np.sum(mag2) + 1e-12)

    # Frecuencia dominante global
    idx_peak = int(np.argmax(mag2))
    df_hz = float(freqs[idx_peak])

    # Potencia en banda 4–10 Hz
    band_mask = (freqs >= 4.0) & (freqs <= 10.0)
    band_power = float(np.sum(mag2[band_mask]))
    spec_power = band_power / total_power

    return df_hz, spec_power


def run_record_v8(brain: PintosBrain, db: str, rec: str, out_dir: Path):
    sig, fs = load_physionet_record(db, rec)
    # Solo primer canal
    ecg = sig[:, 0]

    window_sec = 8.0
    step_sec = 2.0

    n_samples = len(ecg)
    duration_sec = n_samples / fs

    times = np.arange(0.0, duration_sec - window_sec + 1e-6, step_sec)

    rows = []

    for t0 in times:
        i0 = int(t0 * fs)
        i1 = int((t0 + window_sec) * fs)
        if i1 <= i0 or i1 > n_samples:
            continue

        seg = ecg[i0:i1]

        # --- Cerebro híbrido RF+CNN ---
        out = brain.infer_window(seg, fs_in=fs)
        p_rf = out["p_rf"]
        p_cnn = out["p_cnn"]
        p_ens = out["p_ens"]

        # --- Espectro (df_hz + potencia 4–10 Hz) ---
        df_hz, spec_power = compute_df_and_power(seg, fs=250.0)

        # --- Amplitud pico-pico en mV (asumiendo señal ya en mV) ---
        amp_ptp_mv = float(np.ptp(seg))

        # --- SQI / RCP / inestabilidad (de momento, dummies sencillos) ---
        sqi = 1.0  # asume señal limpia (para tests controlados)
        rcp_flag = False
        instability = 0.0  # aquí luego enchufaremos tu instability_score real

        v8_inp = V8Inputs(
            p_ens=p_ens,
            df_hz=df_hz,
            spec_power=spec_power,
            amp_ptp_mv=amp_ptp_mv,
            instability=instability,
            sqi=sqi,
            rcp_flag=rcp_flag,
        )

        dec = pintos_v8_decision(v8_inp)

        rows.append(
            {
                "t_sec": round(float(t0), 2),
                "p_rf": p_rf,
                "p_cnn": p_cnn,
                "p_ens": p_ens,
                "shock_score": dec["shock_score"],
                "df_hz": df_hz,
                "spec_power_4_10": spec_power,
                "amp_ptp_mv": amp_ptp_mv,
                "instability": instability,
                "sqi": sqi,
                "rcp_flag": int(rcp_flag),
                "decision": dec["decision"],
                "veto": int(dec["veto"]),
                "veto_reason": dec["veto_reason"] or "",
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{db}_{rec}_v8.csv"
    df.to_csv(out_path, index=False)
    print(f"   ✅ Guardado CSV V8: {out_path}")


def main():
    print("📦 Cargando PintosBrain híbrido:")
    rf_path = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
    cnn_path = ROOT / "train" / "models" / "pintos_shock_v7_cnn_full.keras"
    print(f"   RF : {rf_path}")
    print(f"   CNN: {cnn_path}")

    brain = PintosBrain(
        rf_path=rf_path,
        cnn_path=cnn_path,
        fs=250.0,
        alpha_rf=0.70,
        alpha_cnn=0.30,
    )

    out_dir = ROOT / "debug_v8"

    # Registros de prueba (puedes añadir/quitar)
    tests = [
        ("mitdb", "100"),
        ("mitdb", "101"),
        ("mitdb", "106"),
        ("mitdb", "118"),
        ("mitdb", "200"),
        ("mitdb", "203"),
        ("mitdb", "207"),
        ("mitdb", "208"),
    ]

    for db, rec in tests:
        print(f"\n🔎 Procesando {db}/{rec}...")
        try:
            run_record_v8(brain, db, rec, out_dir)
        except Exception as e:
            print(f"   ⚠️ Error procesando {db}/{rec}: {e}")

    print("\n✅ DEMO V8 terminada.")


if __name__ == "__main__":
    main()