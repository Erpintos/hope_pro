# validate_qtdb_pro.py
from validate_core import run_db_validation
from player_7pro import (
    detect_r_peaks_neurokit_pro,
    detect_r_peaks_hamilton_pro,
    detect_r_peaks_pantompkins_pro,
    detect_r_peaks_christov_pro,
    detect_r_peaks_elgendi_pro,
    detect_r_peaks_engzee_pro,
    detect_r_peaks_gqrs_pro,
)

if __name__ == "__main__":
    base_path = "qtdb"

    detectors = {
        "Neurokit":    detect_r_peaks_neurokit_pro,
        "Hamilton":    detect_r_peaks_hamilton_pro,
        "PanTompkins": detect_r_peaks_pantompkins_pro,
        "Christov":    detect_r_peaks_christov_pro,
        "Elgendi":     detect_r_peaks_elgendi_pro,
        "Engzee":      detect_r_peaks_engzee_pro,
        "GQRS":        detect_r_peaks_gqrs_pro,
    }

    # Aquí NO pasamos record_ids: el core cogerá todos los 'sel*'
    run_db_validation(
        base_path=base_path,
        record_ids=None,
        detectors=detectors,
        db_name="QTDB_PRO",
        # En QTDB las anotaciones de referencia suelen estar en 'pu'
        ann_exts=("pu", "atr")
    )