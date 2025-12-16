from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
import joblib
from scipy.signal import welch

from dea_core.qrs_module import detect_qrs_pintos
from collections import deque


def extract_shock_features(sig, fs):
    sig = np.asarray(sig, dtype=float)
    N = len(sig)

    duration_sec = float(N / fs)
    energy = float(np.mean(sig ** 2))

    from scipy.signal import welch as welch_sig
    f, Pxx = welch_sig(sig, fs=fs, nperseg=min(1024, N))
    f = np.asarray(f)
    Pxx = np.asarray(Pxx)

    def band_pow(b):
        m = (f >= b[0]) & (f <= b[1])
        if not np.any(m):
            return 0.0
        return float(np.trapz(Pxx[m], f[m]))

    total_pow = band_pow((0.5, fs / 2))
    vf_band = band_pow((4, 10))
    vt_band = band_pow((2, 4))
    low_band = band_pow((0.5, 2))
    hf_band = band_pow((10, 20))

    vf_ratio = vf_band / (total_pow + 1e-9)
    vt_ratio = vt_band / (total_pow + 1e-9)
    low_ratio = low_band / (total_pow + 1e-9)
    hf_ratio = hf_band / (total_pow + 1e-9)

    return np.array([
        duration_sec,
        energy,
        vf_ratio,
        vt_ratio,
        low_ratio,
        hf_ratio,
    ], dtype=float)


def compute_shock_windows(signal, fs, shock_model,
                          win_sec=8.0, step_sec=4.0):
    win_samp = int(win_sec * fs)
    step_samp = int(step_sec * fs)
    N = len(signal)

    shock_probs = []
    shock_flags = []

    THR_SHOCK = 0.1971  # mismo que training

    start = 0
    while start + win_samp <= N:
        end = start + win_samp
        segment = signal[start:end]

        feats = extract_shock_features(segment, fs)
        X = feats.reshape(1, -1)

        p = shock_model.predict_proba(X)[0, 1]
        shock_probs.append(p)

        flag = 1 if p >= THR_SHOCK else 0
        shock_flags.append(flag)

        start += step_samp

    return np.array(shock_probs), np.array(shock_flags)


def x_of_y_decision(flags, x=3, y=4):
    buf = deque(maxlen=y)
    for f in flags:
        buf.append(f)
        if len(buf) == y and sum(buf) >= x:
            return True
    return False


def main():
    ROOT = Path(__file__).resolve().parent
    mit_path = ROOT / "mitbih"

    reports_dir = ROOT / "dea_reports"
    reports_dir.mkdir(exist_ok=True)
    out_csv = reports_dir / "dea_results_mitbih.csv"

    qrs_model = joblib.load(ROOT / "pintos_mitbih_rf_from_7pro.joblib")
    shock_model = joblib.load(ROOT / "pintos_shock_rf.joblib")

    records = ["200", "201", "202", "203", "207", "208", "209", "210", "214"]

    rows = []

    for rec_id in records:
        base = mit_path / rec_id
        print(f"\n📂 [MITBIH] Cargando {base} ...")
        try:
            record = wfdb.rdrecord(str(base))
        except Exception as e:
            print("  ❌ Error leyendo:", e)
            continue

        sig = record.p_signal[:, 0]
        fs = float(record.fs)

        print("  ⚡ Detectando QRS con PINTOS...")
        rpeaks = detect_qrs_pintos(sig, fs, qrs_model, thr=0.5564)
        qrs_count = int(len(rpeaks))
        print(f"  → QRS detectados: {qrs_count}")

        print("  ⚡ Evaluando ventanas shock/no-shock...")
        shock_probs, shock_flags = compute_shock_windows(sig, fs, shock_model)

        total_windows = len(shock_flags)
        shock_count = int(np.sum(shock_flags))
        shock_ratio = shock_count / (total_windows + 1e-9)

        print(f"  → Ventanas: {total_windows}, Shock: {shock_count} "
              f"({shock_ratio*100:.1f} %)")

        MIN_SHOCK_WINDOWS = 10
        MIN_SHOCK_RATIO = 0.12

        global_shock_xofy = x_of_y_decision(shock_flags, x=3, y=4)
        cond_count = shock_count >= MIN_SHOCK_WINDOWS
        cond_ratio = shock_ratio >= MIN_SHOCK_RATIO

        global_shock = global_shock_xofy or (cond_count and cond_ratio)
        decision = "Shock" if global_shock else "No shock"

        print(f"  → DECISIÓN DEL DEA: {decision}")

        rows.append({
            "db": "MITBIH",
            "record": rec_id,
            "qrs_count": qrs_count,
            "windows": total_windows,
            "shock_windows": shock_count,
            "shock_ratio": shock_ratio,
            "decision": decision,
        })

    if not rows:
        print("⚠️ No se ha evaluado ningún registro, no se genera CSV.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\n✅ Resultados MITBIH guardados en: {out_csv}")
    print(df)


if __name__ == "__main__":
    main()
