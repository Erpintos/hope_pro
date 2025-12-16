import wfdb
import joblib
import numpy as np
from pathlib import Path

from dea_core.qrs_module import detect_qrs_pintos
from dea_core.engine import PintosDEAEngine
from validate.utils.report_writer import new_report, save_json
from simulate_dea import extract_shock_features


def validate_record_incart(rec_path, qrs_model_path, shock_model_path):

    record_name = Path(rec_path).name

    report = new_report("INCART", record_name)

    try:
        record = wfdb.rdrecord(rec_path)
    except:
        report["notes"] = "ERROR LOADING RECORD"
        return report

    sig = record.p_signal[:, 0]
    fs = float(record.fs)

    qrs_model = joblib.load(qrs_model_path)
    shock_model = joblib.load(shock_model_path)

    engine = PintosDEAEngine(fs)

    # ---- QRS ----
    rpeaks = detect_qrs_pintos(sig, fs, qrs_model, thr=0.5564)
    report["qrs_detected"] = len(rpeaks)

    # ---- Sliding windows ----
    WIN = 8.0
    STEP = 4.0
    win_samp = int(WIN * fs)
    step_samp = int(STEP * fs)

    start = 0
    total = 0
    shock_count = 0
    last_state = None

    while start + win_samp <= len(sig):
        end = start + win_samp
        seg = sig[start:end]

        feats = extract_shock_features(seg, fs)
        X = feats.reshape(1, -1)
        p = shock_model.predict_proba(X)[0, 1]

        r_in = rpeaks[(rpeaks >= start) & (rpeaks < end)] - start

        state = engine.update(p, segment=seg, rpeaks=r_in, duration_sec=WIN)
        last_state = state

        if state["window_decision"] == "SHOCK":
            shock_count += 1

        total += 1
        start += step_samp

    report["windows_total"] = total
    report["windows_shock"] = shock_count
    report["shock_ratio"] = shock_count / total if total else 0
    report["decision"] = last_state["decision"]
    report["reason"] = last_state["reason"]

    return report



if __name__ == "__main__":

    QRS = "pintos_mitbih_rf_from_7pro.joblib"
    SHOCK = "pintos_shock_rf.joblib"

    records = sorted(Path("incartdb").glob("*.hea"))
    records = [str(r).replace(".hea", "") for r in records]

    for rec in records:
        print(f"→ Validando {rec} ...")
        rep = validate_record_incart(rec, QRS, SHOCK)
        save_json(rep, f"validate/reports/incart_{Path(rec).name}.json")
        print("   Guardado.")