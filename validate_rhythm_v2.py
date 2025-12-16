# validate_rhythm_v2.py
import argparse
import joblib
import numpy as np
import wfdb
from pathlib import Path

from dea_core.features import extract_rhythm_features_v2


def load_model(model_path):
    print(f"🧠 Cargando modelo: {model_path}")
    return joblib.load(model_path)


def analyze_record(rec_path, model, fs_target=250.0, threshold=0.36):
    try:
        record = wfdb.rdrecord(str(rec_path))
        sig = record.p_signal[:, 0]
        fs = record.fs

        WIN_SEC = 8
        STEP_SEC = 2
        win = int(WIN_SEC * fs)
        step = int(STEP_SEC * fs)

        print(f"\n📂 Analizando {rec_path.name} ({len(sig)/fs:.1f}s)...")
        shock_count = 0
        total = 0
        results = []

        for start in range(0, len(sig) - win, step):
            segment = sig[start:start+win]

            feats = extract_rhythm_features_v2(segment, fs)
            X = feats.reshape(1, -1)

            p = model.predict_proba(X)[0, 1]
            is_shock = p >= threshold

            results.append(f"t={start/fs:.1f}s | p={p:.3f} | {'SHOCK' if is_shock else 'NO'}")

            if is_shock:
                shock_count += 1
            total += 1

        ratio = (shock_count/total)*100 if total > 0 else 0
        print(f"📊 Resultado: {shock_count}/{total} ventanas shock ({ratio:.1f}%)")

        print("--- Ejemplos ---")
        for r in results[:3]: print(r)
        print("...")
        for r in results[-3:]: print(r)

        return ratio > 50

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--db_path", required=True)
    args = parser.parse_args()

    model = load_model(args.model)
    base = Path(args.db_path)

    # MITBIH (No shock)
    rec_100 = base/"mitbih/100"
    if rec_100.with_suffix(".hea").exists():
        analyze_record(rec_100, model)

    # VFDB (Shock)
    rec_418 = base/"vfdb/418"
    if rec_418.with_suffix(".hea").exists():
        analyze_record(rec_418, model)

    # Caso ruidoso
    rec_203 = base/"mitbih/203"
    if rec_203.with_suffix(".hea").exists():
        analyze_record(rec_203, model)


if __name__ == "__main__":
    main()