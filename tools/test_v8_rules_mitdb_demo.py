#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path
import sys
import csv

import numpy as np
import wfdb

# ----------------- ROOT / PYTHONPATH -----------------

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from dea_core.engine_v7.brain import PintosBrain
from dea_core.engine_v8.rules import (
    V8Inputs,
    pintos_v8_decision,
    _compute_spectral_features_v8,
)

PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]


def load_physionet_record(db: str, rec: str) -> tuple[np.ndarray, float]:
    """
    Carga un registro local tipo <base>/<db>/<rec>.* desde PHYSIONET_DIRS.
    Devuelve: señal 1D (canal 0) y fs.
    """
    last_err = None
    for base in PHYSIONET_DIRS:
        try:
            rec_path = base / db / rec
            # wfdb.rdsamp acepta ruta completa sin extensión
            sig, fields = wfdb.rdsamp(str(rec_path))
            fs = float(fields["fs"])
            sig = np.asarray(sig[:, 0], dtype=np.float32)
            return sig, fs
        except Exception as e:
            last_err = e
            continue
    raise FileNotFoundError(f"No encuentro {db}/{rec} en PHYSIONET_DIRS ({last_err})")


def run_record_v8(
    brain: PintosBrain,
    db: str,
    rec: str,
    out_dir: Path,
    win_s: float = 8.0,
    step_s: float = 2.0,
) -> None:
    """
    Corre V8 sobre un registro completo y guarda un CSV con:
      t0, p_rf, p_cnn, p_ens, df_hz, spec_power, amp_ptp, decision, score, etc.
    """
    try:
        sig, fs = load_physionet_record(db, rec)
    except Exception as e:
        print(f"   ⚠️ Error cargando {db}/{rec}: {e}")
        return

    n = len(sig)
    print(f"🔎 Procesando {db}/{rec} (N={n}, fs={fs})...")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{db}_{rec}_v8.csv"

    rows = []
    win_n = int(win_s * fs)
    step_n = int(step_s * fs)

    t0 = 0.0
    idx0 = 0
    while idx0 + win_n <= n:
        idx1 = idx0 + win_n
        seg = sig[idx0:idx1]

        # Amplitud pico-pico en últimos 4s (o toda la ventana si es más corta)
        tail_n = int(min(4.0 * fs, len(seg)))
        if tail_n <= 0:
            amp_ptp = 0.0
        else:
            amp_ptp = float(np.ptp(seg[-tail_n:]))

        # Inferencia híbrida RF+CNN
        info = brain.infer_window(seg, fs_in=fs)
        p_rf = float(info["p_rf"])
        p_cnn = float(info["p_cnn"])
        p_ens = float(info["p_ens"])

        # Re-muestreo a 250 Hz para espectro (usamos el método interno)
        seg_250 = brain._resample_to_fs(seg, fs)  # type: ignore[attr-defined]
        df_hz, spec_power = _compute_spectral_features_v8(seg_250, brain.fs)

        # Construir entrada para reglas V8
        vin = V8Inputs(
            t0=t0,
            p_ens=p_ens,
            p_rf=p_rf,
            p_cnn=p_cnn,
            df_hz=df_hz,
            spec_power=spec_power,
            amp_ptp=amp_ptp,
            instability=0.0,   # de momento 0 (sin historial)
            sqi=1.0,           # asumimos señal buena en MITDB/VFDB
            is_rcp=False,
            has_motion=False,
            impedance_ok=True,
        )

        v8_out = pintos_v8_decision(vin)

        rows.append({
            "t0": t0,
            "p_rf": p_rf,
            "p_cnn": p_cnn,
            "p_ens": p_ens,
            "df_hz": df_hz,
            "spec_power": spec_power,
            "amp_ptp": amp_ptp,
            "decision": v8_out["decision"],
            "shock_score": v8_out["shock_score"],
            "score_ml": v8_out["score_ml"],
            "score_hz": v8_out["score_hz"],
            "score_spec": v8_out["score_spec"],
            "score_hist": v8_out["score_hist"],
            "veto": v8_out["veto"],
            "veto_reason": v8_out["veto_reason"],
        })

        t0 += step_s
        idx0 += step_n

    # Guardar CSV
    fieldnames = [
        "t0",
        "p_rf",
        "p_cnn",
        "p_ens",
        "df_hz",
        "spec_power",
        "amp_ptp",
        "decision",
        "shock_score",
        "score_ml",
        "score_hz",
        "score_spec",
        "score_hist",
        "veto",
        "veto_reason",
    ]
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"   ✅ Guardado CSV V8: {out_csv}")


def main() -> None:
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

    # Solo los 3 episodios que quieres mirar ahora
    records = [
        ("vfdb", "424"),
        ("vfdb", "426"),
        ("mitdb", "207"),
    ]

    for db, rec in records:
        try:
            run_record_v8(brain, db, rec, out_dir)
        except Exception as e:
            print(f"   ⚠️ Error procesando {db}/{rec}: {e}")

    print("\n✅ DEMO V8 terminada.")


if __name__ == "__main__":
    main()