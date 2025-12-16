#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEBUG COMPLETO PINTOS_V7 (RF_MASTER + CNN + Motor V7)
-----------------------------------------------------
- Usa el cerebro V7 (RF+CNN) para calcular p_ens por ventana.
- Pasa p_ens al motor Pintos_V7 (ratio + deuda).
- Evalúa registros "difíciles" de MITBIH / AFDB / VFDB, etc.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import wfdb

# ------------------ PATH PROYECTO ------------------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Cerebro + Motor
from dea_core.engine_v7.brain import load_default_brain
from dea_core.engine_v7.core import create_default_engine


# ------------------ CONFIG DBs ------------------

DB_ROOT_STD = ROOT / "data" / "physionet"

DB_MAP = {
    "MITBIH": "mitdb",
    "AFDB": "afdb",
    "LTAFDB": "ltafdb",
    "EDB": "edb",
    "SDDB": "sddb",
    "VFDB": "vfdb",
}


@dataclass
class HR:
    db: str
    record: str


# Partidos duros: NO_SHOCK, ruidosos y SHOCK reales
HARD_RECORDS = [
    # MITBIH (casos típicos)
    HR("MITBIH", "200"),
    HR("MITBIH", "201"),
    HR("MITBIH", "202"),
    HR("MITBIH", "203"),
    HR("MITBIH", "208"),
    HR("MITBIH", "209"),
    HR("MITBIH", "210"),
    HR("MITBIH", "106"),
    HR("MITBIH", "108"),
    HR("MITBIH", "109"),
    HR("MITBIH", "118"),
    # AFDB (FA)
    HR("AFDB", "04015"),
    # VFDB (muertos)
    HR("VFDB", "418"),
    HR("VFDB", "419"),
    HR("VFDB", "420"),
    HR("VFDB", "421"),
    HR("VFDB", "423"),
    HR("VFDB", "424"),
    HR("VFDB", "425"),
]


# ------------------ UTILIDADES ------------------


def find_record_path(db: str, record: str) -> Path | None:
    """Busca el .hea en data/physionet y subcarpetas."""
    folder = DB_MAP.get(db, db.lower())
    base_dir = DB_ROOT_STD / folder

    # Busca recursivo (soporta 1.0.0 y similares)
    candidates = list(base_dir.rglob(f"{record}.hea"))
    if not candidates:
        return None
    return candidates[0].with_suffix("")


def load_full_record(db: str, record: str) -> tuple[np.ndarray, float]:
    """
    Devuelve (señal, fs) como float32.
    """
    path = find_record_path(db, record)
    if path is None:
        raise FileNotFoundError(f"No encuentro {db}/{record} en {DB_ROOT_STD}")

    sig, meta = wfdb.rdsamp(str(path), channels=[0])
    fs = float(meta["fs"])
    return sig[:, 0].astype(np.float32), fs


def resample_to_target(sig: np.ndarray, fs_orig: float, target_fs: float = 250.0) -> tuple[np.ndarray, float]:
    if abs(fs_orig - target_fs) < 1.0:
        return sig, fs_orig
    new_len = int(len(sig) * target_fs / fs_orig)
    sig_rs = scipy.signal.resample(sig, new_len)
    return sig_rs.astype(np.float32), target_fs


# ------------------ DEBUG POR REGISTRO ------------------


def debug_record(hr: HR, brain, engine, out_dir: Path) -> None:
    print(f"\n🔍 Episodio V7: {hr.db}/{hr.record}")

    try:
        full_sig, fs_orig = load_full_record(hr.db, hr.record)
    except Exception as e:
        print(f"   ⚠️ Saltando {hr.db}/{hr.record}: {e}")
        return

    # Normalizamos a 250 Hz (coherente con entrenamiento V7)
    full_sig, fs = resample_to_target(full_sig, fs_orig, 250.0)

    win_sec = 8.0
    step_sec = 0.5
    win_samples = int(win_sec * fs)
    step_samples = int(step_sec * fs)

    rows = []
    shock_found = False
    first_shock_t = None

    # Reseteamos el motor antes de cada episodio
    engine.reset()

    for start in range(0, len(full_sig) - win_samples, step_samples):
        segment = full_sig[start : start + win_samples]
        t_center = (start + win_samples / 2) / fs

        # 1) Cerebro: RF + CNN
        try:
            brain_out = brain.infer_window(segment, fs)
        except Exception as e:
            print(f"   ❌ Error cerebro en t={t_center:.1f}s: {e}")
            break

        p_rf = float(brain_out["p_rf"])
        p_cnn = float(brain_out["p_cnn"])
        p_ens = float(brain_out["p_ens"])

        # 2) Motor temporal V7
        out = engine.step(t_center, p_ens)

        rows.append(
            {
                "t": round(t_center, 3),
                "p_rf": round(p_rf, 4),
                "p_cnn": round(p_cnn, 4),
                "p_ens": round(p_ens, 4),
                "ratio": round(out["ratio"], 4),
                "debt": round(out["debt"], 4),
                "decision": out["dec"],
            }
        )

        if out["dec"] == "SHOCK_ADVISED" and not shock_found:
            shock_found = True
            first_shock_t = t_center

    # Guardar CSV
    df = pd.DataFrame(rows)
    out_path = out_dir / f"debug_v7_{hr.db}_{hr.record}.csv"
    df.to_csv(out_path, index=False)

    if shock_found:
        print(f"   ⚡ SHOCK DETECTADO en t={first_shock_t:.1f}s")
    else:
        print("   ✅ NO SHOCK en todo el registro.")


# ------------------ MAIN ------------------


def main():
    print("🧠 Cargando cerebro V7 (RF_MASTER + CNN)...")
    brain = load_default_brain()

    print("🛞 Creando motor temporal Pintos_V7...")
    engine = create_default_engine(debug=False)

    out_dir = ROOT / "debug_v7_hard"
    out_dir.mkdir(exist_ok=True)
    print(f"📁 Salida CSV: {out_dir}")

    for hr in HARD_RECORDS:
        debug_record(hr, brain, engine, out_dir)


if __name__ == "__main__":
    main()