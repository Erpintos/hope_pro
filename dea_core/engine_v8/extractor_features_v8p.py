#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import scipy.signal

FEATURE_NAMES_V8P = [
    # Amplitud
    "amp_ptp_raw",
    "amp_ptp_filt",

    # Impedancia
    "imp_mean",
    "imp_std",
    "imp_slope",

    # Espectro 1D ECG
    "df_hz",
    "pow_rel_4_10",
    "spec_entropy",
    "spec_energy_3d_sum",
    "spec_energy_3d_peak",

    # Morphology
    "qrs_width_est",
    "curvature_mean",
    "curvature_std",

    # Temporal / histéresis
    "energy_trend",
    "amp_trend",
]

def compute_features_v8p(sig_250, imp_250=None, fs=250.0):
    sig = np.asarray(sig_250, dtype=np.float32).flatten()
    fs = float(fs)

    # Amplitud
    amp_ptp_raw = float(np.max(sig) - np.min(sig))

    # Filtrado 5–20 Hz
    sos = scipy.signal.butter(2, [5,20], 'bandpass', fs=fs, output='sos')
    filt = scipy.signal.sosfilt(sos, sig)
    amp_ptp_filt = float(np.max(filt) - np.min(filt))

    # Impedancia (si no viene → ceros)
    if imp_250 is None:
        imp_mean = 0.0
        imp_std = 0.0
        imp_slope = 0.0
    else:
        imp = np.asarray(imp_250, dtype=np.float32).flatten()
        imp_mean = float(np.mean(imp))
        imp_std = float(np.std(imp))
        if len(imp) > 2:
            imp_slope = float(np.polyfit(np.arange(len(imp)), imp, 1)[0])
        else:
            imp_slope = 0.0

    # Espectro 1D
    fft = np.fft.rfft(sig - np.mean(sig))
    pow_spec = np.abs(fft)**2 + 1e-12
    freqs = np.fft.rfftfreq(len(sig), 1/fs)
    total = float(np.sum(pow_spec))

    k = int(np.argmax(pow_spec))
    df_hz = float(freqs[k])

    mask = (freqs >= 4) & (freqs <= 10)
    pow_rel_4_10 = float(np.sum(pow_spec[mask]) / total)

    p = pow_spec / total
    spec_entropy = float(-np.sum(p*np.log2(p)))

    # Espectro 3D
    f, t, Z = scipy.signal.stft(sig, fs=fs, nperseg=128)
    Zp = np.abs(Z)
    spec_energy_3d_sum = float(np.sum(Zp))
    spec_energy_3d_peak = float(np.max(Zp))

    # Curvatura
    d1 = np.gradient(sig)
    d2 = np.gradient(d1)
    curv = np.abs(d2) / (np.power(1 + d1*d1, 1.5) + 1e-9)
    curvature_mean = float(np.mean(curv))
    curvature_std = float(np.std(curv))

    # Tendencias
    energy_trend = float(np.mean(sig**2))
    amp_trend = float(amp_ptp_raw)

    return [
        amp_ptp_raw, amp_ptp_filt,
        imp_mean, imp_std, imp_slope,
        df_hz, pow_rel_4_10, spec_entropy,
        spec_energy_3d_sum, spec_energy_3d_peak,
        qrs_width(sig, fs=fs),
        curvature_mean, curvature_std,
        energy_trend, amp_trend,
    ], FEATURE_NAMES_V8P


def qrs_width(sig, fs=250.0):
    try:
        sos = scipy.signal.butter(2, [5,20], 'bandpass', fs=fs, output='sos')
        f = scipy.signal.sosfilt(sos, sig)
        p = np.argmax(np.abs(f))
        half = 0.5 * np.abs(f[p])
        l, r = p, p
        while l>0 and np.abs(f[l])>half: l -= 1
        while r<len(f)-1 and np.abs(f[r])>half: r += 1
        return float((r-l)/fs*1000.0)
    except:
        return 0.0