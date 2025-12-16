#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import wfdb

WIN_SEC = 2.5

def get_segments(record_path):
    r = wfdb.rdrecord(record_path)
    s = r.p_signal[:,0]  # lead 0
    try:
        ann = wfdb.rdann(record_path, 'atr')
        symbols = ann.symbol
        samples = ann.sample
    except:
        return [], [], r.fs
    
    fs = r.fs
    win_samp = int(WIN_SEC * fs)

    shock_segments = []
    noshock_segments = []

    for i in range(len(symbols)):
        label = symbols[i]

        # VF / VT sostenida según Physionet
        if label in ["V", "F"]:
            start = samples[i]
            end = start + win_samp
            if end <= len(s):
                shock_segments.append(s[start:end])
        else:
            start = samples[i]
            end = start + win_samp
            if end <= len(s):
                noshock_segments.append(s[start:end])

    return shock_segments, noshock_segments, fs

def extract_feat(seg, fs):
    """ Aquí va la física nueva AGC + bandas espectrales """
    seg = seg - np.mean(seg)
    seg = seg / (np.max(np.abs(seg)) + 1e-9)

    # FFT
    freqs = np.fft.rfftfreq(len(seg), d=1/fs)
    spec = np.abs(np.fft.rfft(seg))**2

    def band(f1, f2):
        m = (freqs >= f1) & (freqs <= f2)
        if np.sum(m)==0: return 0.0
        return np.trapz(spec[m], freqs[m])

    total = band(1, 30)
    vf = band(3, 9)
    vt = band(2, 4)
    low = band(1, 3)
    high = band(10, 20)

    return {
        "total": total,
        "vf": vf,
        "vt": vt,
        "low": low,
        "high": high,
        "vf_ratio": vf / (total + 1e-9),
        "vt_ratio": vt / (total + 1e-9),
    }

def main():
    bases = ["vfdb", "cudb"]
    rows = []

    for base in bases:
        root = base
        print(f"📡 Procesando base: {base}")

        for f in os.listdir(root):
            if not f.endswith(".dat"): continue
            rec = f.replace(".dat","")
            print("→ Registro:", rec)

            shock, noshock, fs = get_segments(os.path.join(root, rec))

            for s in shock:
                feats = extract_feat(s, fs)
                feats["label"] = 1
                rows.append(feats)

            for s in noshock:
                feats = extract_feat(s, fs)
                feats["label"] = 0
                rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv("shock_windows_vfdb_cudb.csv", index=False)
    print("\n💾 Guardado shock_windows_vfdb_cudb.csv")

if __name__ == "__main__":
    main()