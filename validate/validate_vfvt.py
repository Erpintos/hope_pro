import wfdb
import joblib
import numpy as np
from pathlib import Path
import json
import sys

# Añadir raíz del proyecto al sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from dea_core.engine import PintosDEAEngine
from simulate_dea import extract_shock_features
from dea_core.qrs_module import detect_qrs_pintos


# ======================================
#   Evaluar un segmento (VF / VT / NSR)
# ======================================
def evaluate_segment(record_path, qrs_model, shock_model, seg_type):
    record = wfdb.rdrecord(str(record_path))
    sig = record.p_signal[:, 0]
    fs = float(record.fs)

    # QRS detection
    rpeaks = detect_qrs_pintos(sig, fs, qrs_model, thr=0.5564)

    engine = PintosDEAEngine(fs=fs)

    WIN_SEC = 8.0
    STEP_SEC = 4.0

    win_samp = int(WIN_SEC * fs)
    step_samp = int(STEP_SEC * fs)

    start = 0
    i = 0

    total_windows = 0
    shock_windows = 0

    # Ventanas deslizantes
    while start + win_samp <= len(sig):

        end = start + win_samp
        win = sig[start:end]

        # R-peaks en la ventana
        r_in = rpeaks[(rpeaks >= start) & (rpeaks < end)] - start

        # Features shock
        feats = extract_shock_features(win, fs).reshape(1, -1)
        p_shock = shock_model.predict_proba(feats)[0, 1]

        # Engine
        state = engine.update(
            p_shock,
            segment=win,
            rpeaks=r_in,
            duration_sec=WIN_SEC
        )

        if state["decision"] == "SHOCK_ADVISED":
            shock_windows += 1

        total_windows += 1
        i += 1
        start += step_samp

    # Resultado global del segmento
    is_shock = shock_windows > 0

    return {
        "record": str(record_path),
        "windows": total_windows,
        "shock_windows": shock_windows,
        "truth": seg_type,
        "result": "SHOCK" if is_shock else "NO_SHOCK"
    }


# ======================================
#   MAIN VF/VT VALIDATION
# ======================================
def main():

    print("\nVALIDACIÓN VF/VT – PINTOS DEA\n====================================")

    # Modelos
    qrs_model   = joblib.load(ROOT / "pintos_mitbih_rf_from_7pro.joblib")
    shock_model = joblib.load(ROOT / "pintos_shock_rf.joblib")

    # Base MITBIH VF/VT (registros típicos)
    VFVT_LIST = [
        ("mitbih/207", "VF"),
        ("mitbih/208", "VF"),
        ("mitbih/200", "NSR"),
        ("mitbih/201", "NSR"),
        ("mitbih/203", "NSR"),
        ("mitbih/209", "NSR"),
        ("mitbih/210", "NSR"),
        ("mitbih/214", "NSR"),
    ]

    results = []

    for rec, lab in VFVT_LIST:
        print(f"Procesando {rec} ({lab}) ...")
        record_path = ROOT / rec

        r = evaluate_segment(record_path, qrs_model, shock_model, lab)
        results.append(r)

    # Calcular métricas
    TP = sum(1 for r in results if r["truth"] != "NSR" and r["result"] == "SHOCK")
    FN = sum(1 for r in results if r["truth"] != "NSR" and r["result"] != "SHOCK")
    TN = sum(1 for r in results if r["truth"] == "NSR" and r["result"] != "SHOCK")
    FP = sum(1 for r in results if r["truth"] == "NSR" and r["result"] == "SHOCK")

    sensitivity = TP / (TP + FN + 1e-9)
    specificity = TN / (TN + FP + 1e-9)

    report = {
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "records": results
    }

    # Guardar reporte JSON
    out = ROOT / "validate" / "reports" / "vfvt_report.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=4)

    print("\nRESULTADOS VF/VT:")
    print(f" Sensibilidad: {sensitivity*100:.2f}%")
    print(f" Especificidad: {specificity*100:.2f}%")
    print(f" TP={TP}  FP={FP}  TN={TN}  FN={FN}")
    print(f"\n💾 Guardado en {out}\n")


if __name__ == "__main__":
    main()