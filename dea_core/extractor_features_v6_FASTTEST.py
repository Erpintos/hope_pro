"""
EXTRACTOR V6 - FASTTEST (Versión ultrarrápida para benchmark)
-------------------------------------------------------------
Este archivo NO sustituye al extractor real.
Sirve solo para medir velocidad.
"""

from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks, welch
from scipy.stats import entropy

# ---------------------------
# MATEMÁTICAS RÁPIDAS
# ---------------------------

def _lzc_fast(x):
    if len(x) == 0: return 0.0
    b = (x > np.mean(x)).astype(np.int8)
    return float(np.count_nonzero(np.diff(b)) / len(x))

def _sampen_fast(x):
    if len(x) < 3: return 0.0
    s = np.std(x)
    if s < 1e-9: return 0.0
    x = (x - np.mean(x)) / s
    return float(np.std(np.diff(np.diff(x))))

def _phase_fast(x, delay):
    if len(x) < delay + 1: return 0.0
    return float(np.std(np.sqrt(x[:-delay]**2 + x[delay:]**2)))

def _spectral_fast(x, fs):
    f, P = welch(x, fs=fs, nperseg=min(256, len(x)))
    total = np.sum(P)
    if total < 1e-12:
        return 0,0,0,0,0
    Pn = P / total
    spec_ent = entropy(Pn)

    mask_amsa = (f>=2)&(f<=48)
    amsa = np.sum(np.sqrt(P[mask_amsa])*f[mask_amsa])/fs if np.any(mask_amsa) else 0

    mask_fv = (f>=8)&(f<=14)
    e_fv = np.sum(P[mask_fv])/total if np.any(mask_fv) else 0

    mean_f = np.sum(f*Pn)
    bw = np.sqrt(np.sum(((f-mean_f)**2)*Pn))

    mask_org = (f>=2)&(f<=20)
    org = np.max(P[mask_org]) / np.sum(P[mask_org]) if np.any(mask_org) else 0

    return spec_ent, amsa, e_fv, bw, org

# ---------------------------
# INTERFAZ PRINCIPAL
# ---------------------------

FEATURE_NAMES = [
    "acf_max", "acf_decay",
    "sdnn", "rmssd",
    "sampen", "lzc",
    "spec_energy_fv", "spec_bw",
    "amsa", "spec_ent", "org_idx",
    "slope_mean", "amp_std",
    "acc_rms", "phase_area", "flow_proxy",
    "energy", "zcr"
]

def compute_features_v6(x, fs):
    x = np.asarray(x, float)
    if x.ndim > 1: x = x.ravel()

    maxv = np.max(np.abs(x))
    xn = x/maxv if maxv>1e-6 else x

    # HRV
    peaks, _ = find_peaks(xn, distance=int(0.25*fs), height=0.4)
    if len(peaks)>1:
        rr = np.diff(peaks)/fs
        sdnn = float(np.std(rr))
        rmssd = float(np.sqrt(np.mean(np.diff(rr)**2)))
    else:
        sdnn = rmssd = 0.0

    # ACORR rápida
    xc = xn - np.mean(xn)
    var = np.sum(xc**2)
    ac = np.correlate(xc, xc, mode="full")[len(x)-1:] / var if var>0 else np.zeros(1)
    acf_max = float(np.max(ac[1:])) if len(ac)>1 else 0.0
    idx = np.argmax(ac < 0.5) if np.any(ac < 0.5) else len(ac)
    acf_decay = idx / fs

    # Matemáticas
    sampen = _sampen_fast(xn)
    lzc = _lzc_fast(xn)
    phase = _phase_fast(xn, delay=int(0.04*fs))

    # Espectro
    sp_ent, amsa, e_fv, bw, org = _spectral_fast(x, fs)

    # Física
    vel = np.diff(xn)
    acc = np.diff(vel)
    slope = float(np.mean(np.abs(vel))) if len(vel)>0 else 0.0
    acc_rms = float(np.sqrt(np.mean(acc**2))) if len(acc)>0 else 0.0
    amp_std = float(np.std(x))
    energy = float(np.mean(x**2))
    zcr = float(np.count_nonzero(np.diff(np.sign(xn))) / (2*len(x)))

    # Flow proxy
    f_lf, P_lf = welch(xn, fs=fs, nperseg=min(256, len(x)))
    mask = (f_lf>=0.05)&(f_lf<=0.5)
    flow_proxy = float(np.sum(P_lf[mask]) / (np.sum(P_lf)+1e-9))

    feats = np.array([
        acf_max, acf_decay,
        sdnn, rmssd,
        sampen, lzc,
        e_fv, bw,
        amsa, sp_ent, org,
        slope, amp_std,
        acc_rms, phase, flow_proxy,
        energy, zcr
    ])

    return feats, FEATURE_NAMES