import sys
from pathlib import Path

# Añadir raíz del proyecto al path (hope_pro)
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import wfdb
import joblib
import numpy as np

from dea_core.qrs_module import detect_qrs_pintos
from dea_core.engine import PintosDEAEngine
from validate.utils.report_writer import new_report, save_json
from simulate_dea import extract_shock_features   # REUTILIZADO

def validate_record_mitbih(rec_path, qrs_model_path, shock_model_path):

    record_name = Path(rec_path).name

    # Base del informe
    report = new_report("MITBIH", record_name)

    try:
        record = wfdb.rdrecord(rec_path)
    except:
        report["notes"] = "ERROR LOADING RECORD"
        return report

    sig = record.p_signal[:, 0]
    fs = float(record.fs)

    qrs_model = joblib.load(qrs_model_path)
    shock_model = joblib.load(shock_model_path)

    # Engine
    engine = PintosDEAEngine(fs)

    # QRS
    rpeaks = detect_qrs_pintos(sig, fs, qrs_model, thr=0.5564)
    report["qrs_detected"] = len(rpeaks)

    # Ventanas
    WIN = 8.0
    STEP = 4.0
    win_samp = int(WIN * fs)
    step_samp = int(STEP * fs)

    start = 0
    shock_count = 0
    total = 0
    last_state = None

    while start + win_samp <= len(sig):
        end = start + win_samp
        segment = sig[start:end]

        feats = extract_shock_features(segment, fs)
        X = feats.reshape(1, -1)
        p = shock_model.predict_proba(X)[0, 1]

        r_in = rpeaks[(rpeaks >= start) & (rpeaks < end)] - start

        state = engine.update(p, segment=segment, rpeaks=r_in, duration_sec=WIN)
        last_state = state

        if state["window_decision"] == "SHOCK":
            shock_count += 1

        total += 1
        start += step_samp

    # Rellenar informe
    report["windows_total"] = total
    report["windows_shock"] = shock_count
    report["shock_ratio"] = shock_count / total if total else 0
    report["decision"] = last_state["decision"]
    report["reason"] = last_state["reason"]

    return report


if __name__ == "__main__":
    QRS = "pintos_mitbih_rf_from_7pro.joblib"
    SHOCK = "pintos_shock_rf.joblib"

    records = [
        "mitbih/200",
        "mitbih/201",
        "mitbih/202",
        "mitbih/203",
        "mitbih/207",
        "mitbih/208",
        "mitbih/209",
        "mitbih/210",
        "mitbih/214",
    ]

    for rec in records:
        print(f"→ Validando {rec} ...")
        report = validate_record_mitbih(rec, QRS, SHOCK)
        save_json(report, f"validate/reports/mitbih_{Path(rec).name}.json")
        print("   Guardado.")