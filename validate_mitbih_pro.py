# validate_mitbih_pro.py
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
    base_path = "mitbih"   # carpeta local
    detectors = {
        "Neurokit":    detect_r_peaks_neurokit_pro,
        "Hamilton":    detect_r_peaks_hamilton_pro,
        "PanTompkins": detect_r_peaks_pantompkins_pro,
        "Christov":    detect_r_peaks_christov_pro,
        "Elgendi":     detect_r_peaks_elgendi_pro,
        "Engzee":      detect_r_peaks_engzee_pro,
        "GQRS":        detect_r_peaks_gqrs_pro,
    }

    # Si quieres solo los 48 clásicos, pon aquí la lista;
    # si no, None y cogerá todos los registros.
    record_ids = [
        "100","101","102","103","104","105","106","107","108","109",
        "111","112","113","114","115","116","117","118","119","121",
        "122","123","124","200","201","202","203","205","207","208",
        "209","210","212","213","214","215","217","219","220","221",
        "222","223","228","230","231","232","233","234"
    ]

    run_db_validation(
        base_path=base_path,
        record_ids=record_ids,
        detectors=detectors,
        db_name="MIT-BIH_PRO"
    )