
# ======================
# WRAPPER PRINCIPAL
# ======================

def compute_brain_metrics_v10(w, fs, rr_ms=None):
    """
    Devuelve un dict con todas las métricas cerebro para UNA ventana.
    rr_ms: lista de RR-intervals en ms dentro de esa ventana (opcional).
    """
    rr_ms = [] if rr_ms is None else rr_ms

    df = compute_df_hz(w, fs)
    spec_p = compute_spec_power_4_10(w, fs)
    amp = compute_amp_ptp_mv(w)
    inst = compute_instability(w, fs)
    sqi = compute_sqi(w, fs)
    se  = compute_sampen(w)

    lpm = compute_lpm_from_rr(rr_ms)
    sdnn = compute_sdnn_ms(rr_ms)
    rpm = estimate_rpm_from_ecg(w, fs)
    ratio, incoh = compute_coherence_df_lpm(df, lpm if lpm > 0 else 1.0)

    return {
        "df_hz": df,
        "spec_power_4_10": spec_p,
        "amp_ptp_mv": amp,
        "instability": inst,
        "sqi": sqi,
        "sampen": se,
        "lpm": lpm,
        "sdnn_ms": sdnn,
        "rpm": rpm,
        "coherence_ratio": ratio,
        "coherence_incoherent": incoh,
    }