#!/usr/bin/env python3
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import welch
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT

# Bases: carpetas locales con .dat/.hea
BASES = {
    "MITBIH": "mitbih",
    "INCART": "incartdb",
    "FANTASIA": "fantasia",
    "NSRDB": "nsrdb",
    "VFDB": "vfdb",
    "CUDB": "cudb",
}

WIN_SEC = 8.0
STEP_SEC = 4.0

# Registros shock/no-shock por base
SHOCK_LISTS = {
    "MITBIH":     ["205"],       # único sostenido
    "INCART":     [],
    "FANTASIA":   [],
    "NSRDB":      [],
    "VFDB":       "ALL_SHOCK",   # todos VFDB son shock
    "CUDB":       "ALL_SHOCK",   # todos CUDB son shock
}

def extract_features(sig, fs):
    sig = np.asarray(sig, float)
    N = len(sig)

    m = np.max(np.abs(sig))
    if m != 0: sig = sig / m

    duration_sec = float(N / fs)
    energy = float(np.mean(sig**2))

    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))

    def band(b):
        m = (f >= b[0]) & (f <= b[1])
        return float(np.trapz(Pxx[m], f[m])) if np.any(m) else 0.0

    total = band((1,30))
    vf = band((3,9))
    vt = band((2,4))
    low = band((1,3))
    high = band((10,20))

    return {
        "duration_sec": duration_sec,
        "energy": energy,
        "vf_ratio": vf/(total+1e-9),
        "vt_ratio": vt/(total+1e-9),
        "low_ratio": low/(total+1e-9),
        "hf_ratio": high/(total+1e-9),
    }

def process_base(name, folder):
    print(f"\n=== {name} ===")
    base_path = ROOT / folder
    records = sorted(p.stem for p in base_path.glob("*.dat"))
    if not records:
        print("No hay registros")
        return None

    rows = []
    for rec in records:
        print(f"→ {rec}")
        try:
            r = wfdb.rdrecord(str(base_path/rec))
        except:
            print("  ❌ ERROR leyendo")
            continue

        fs = float(r.fs)
        sig = r.p_signal[:,0]

        win = int(WIN_SEC*fs)
        step = int(STEP_SEC*fs)

        start=0
        while start+win <= len(sig):
            seg = sig[start:start+win]

            feats = extract_features(seg, fs)
            feats["db"] = name
            feats["record"] = rec
            feats["start_sec"] = start/fs
            feats["end_sec"] = (start+win)/fs

            # Etiquetado
            if SHOCK_LISTS[name] == "ALL_SHOCK":
                feats["shock"] = 1
            else:
                feats["shock"] = 1 if rec in SHOCK_LISTS[name] else 0

            rows.append(feats)

            start += step

    return pd.DataFrame(rows)


def main():
    for base, folder in BASES.items():
        df = process_base(base, folder)
        if df is None: 
            continue
        out = OUT / f"shock_windows_{base.lower()}.csv"
        df.to_csv(out, index=False)
        print(f"💾 Guardado: {out}")

if __name__ == "__main__":
    main()