#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import wfdb

# ================== CONFIG ==================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from dea_core.engine_v7.brain import PintosBrain  # type: ignore

PHYSIONET_ROOT = ROOT / "data" / "physionet"

RF_PATH  = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
CNN_PATH = ROOT / "train" / "models" / "pintos_shock_v8_cnn_finetuned.keras"

FS_TARGET = 250.0
WIN_SEC   = 8.0
STEP_SEC  = 2.0

EPISODES = [
    ("mitdb", "207"),
    ("vfdb", "424"),
    ("vfdb", "426"),
]

# ================== UTILIDADES ==================

def compute_df_and_power(sig_250: np.ndarray) -> tuple[float, float]:
    """Frecuencia dominante y potencia relativa 4–10 Hz sobre señal ya a 250 Hz."""
    x = np.asarray(sig_250, dtype=np.float32).flatten()
    n = len(x)
    if n < 8:
        return 0.0, 0.0

    x = x - np.mean(x)
    window = np.hanning(n).astype(np.float32)
    xw = x * window

    fft = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(n, d=1.0 / FS_TARGET)
    mag2 = np.abs(fft) ** 2

    valid = freqs > 0.0
    if not np.any(valid):
        return 0.0, 0.0

    freqs_v = freqs[valid]
    mag2_v  = mag2[valid]

    idx_peak = int(np.argmax(mag2_v))
    df_hz = float(freqs_v[idx_peak])

    total_power = float(np.sum(mag2_v) + 1e-12)
    band_mask = (freqs_v >= 4.0) & (freqs_v <= 10.0)
    if np.any(band_mask):
        band_power = float(np.sum(mag2_v[band_mask]))
        spec_power = band_power / total_power
    else:
        spec_power = 0.0

    return df_hz, spec_power


def resample_to_250(sig: np.ndarray, fs_in: float) -> np.ndarray:
    """Re-muestrea TODO el episodio a 250 Hz vía FFT."""
    sig = np.asarray(sig, dtype=np.float32).flatten()
    if abs(fs_in - FS_TARGET) < 1.0:
        return sig
    new_len = int(len(sig) * FS_TARGET / fs_in)
    return np.real(np.fft.irfft(np.fft.rfft(sig), n=new_len)).astype(np.float32)


def load_record(db: str, rec: str) -> tuple[np.ndarray, float]:
    path = str(PHYSIONET_ROOT / db / rec)
    sig, meta = wfdb.rdsamp(path)
    sig_raw = sig[:, 0].astype(np.float32)
    fs = float(meta["fs"])
    return sig_raw, fs


def count_runs_ge5(mask: np.ndarray) -> tuple[int, list[tuple[int,int]]]:
    """
    Cuenta cuántos bloques de >=5 True hay
    y devuelve además las posiciones (start, end).
    """
    runs = 0
    spans: list[tuple[int,int]] = []
    count = 0
    start = 0
    for i, v in enumerate(mask):
        if v:
            if count == 0:
                start = i
            count += 1
        else:
            if count >= 5:
                runs += 1
                spans.append((start, i-1))
            count = 0
    if count >= 5:
        runs += 1
        spans.append((start, len(mask)-1))
    return runs, spans


# ================== MAIN ==================

def main():
    print("🚀 TEST REGLA ESTRICTA V8 PARA 207 + VFDB")

    brain = PintosBrain(
        rf_path=RF_PATH,
        cnn_path=CNN_PATH,
        fs=FS_TARGET,
        alpha_rf=0.70,
        alpha_cnn=0.30,
    )

    for db, rec in EPISODES:
        print(f"\n🔎 Episodio: {db}/{rec}")
        sig_raw, fs = load_record(db, rec)
        sig_250 = resample_to_250(sig_raw, fs)

        win_raw  = int(WIN_SEC * fs)
        step_raw = int(STEP_SEC * fs)
        win_250  = int(WIN_SEC * FS_TARGET)
        step_250 = int(STEP_SEC * FS_TARGET)

        idx_r = 0
        idx_2 = 0

        flags = []  # True si esta ventana cumple todos los criterios

        while idx_r + win_raw <= len(sig_raw) and idx_2 + win_250 <= len(sig_250):
            seg_raw = sig_raw[idx_r : idx_r + win_raw]
            seg_250 = sig_250[idx_2 : idx_2 + win_250]

            t0 = idx_r / fs

            out = brain.infer_window(seg_raw, fs)
            p_ens = float(out["p_ens"])
            df_hz, spec_power = compute_df_and_power(seg_250)
            amp_mV = float(np.max(seg_raw) - np.min(seg_raw))

            cond = (
                (p_ens > 0.70) and
                (df_hz > 3.0) and
                (spec_power > 0.40) and
                (amp_mV > 0.20)
            )
            flags.append(cond)

            if cond:
                print(f"  t={t0:7.2f}s  p_ens={p_ens:5.3f}  df={df_hz:4.2f}Hz  "
                      f"spec={spec_power:4.2f}  amp={amp_mV:5.3f}  -> CANDIDATO")

            idx_r += step_raw
            idx_2 += step_250

        flags_arr = np.array(flags, dtype=bool)
        total_cand = int(flags_arr.sum())
        runs, spans = count_runs_ge5(flags_arr)

        print(f"\n   ➤ Ventanas candidata SHOCK (regla estricta): {total_cand}")
        print(f"   ➤ Bloques de ≥5 ventanas consecutivas: {runs}")

        for (i0, i1) in spans:
            t_ini = i0 * STEP_SEC
            t_fin = i1 * STEP_SEC + WIN_SEC
            print(f"      · Bloque {i0}-{i1}  ~  t ≈ [{t_ini:.1f}s  –  {t_fin:.1f}s]")

        if runs > 0:
            print("   ✅ HABRÍA DISPARO con la regla estricta.")
        else:
            print("   ❌ NO habría disparo con la regla estricta.")

if __name__ == "__main__":
    main()
