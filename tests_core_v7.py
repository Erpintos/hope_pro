#!/usr/bin/env python3
from dea_core.engine_v7.core import Pintos_V7, PintosConfig

def run_seq(name, seq_rf, seq_cnn):
    print(f"\n===== {name} =====")
    cfg = PintosConfig(debug=True)
    engine = Pintos_V7(cfg=cfg)

    t = 0.0
    dt = 2.0  # por ejemplo, 2s por ventana
    for i, (p_rf, p_cnn) in enumerate(zip(seq_rf, seq_cnn)):
        out = engine.step(t, p_rf, p_cnn)
        print(
            f"t={i:02d} ({t:5.1f}s) | "
            f"rf={p_rf:.2f} cnn={p_cnn:.2f} | "
            f"p_ens={out['p_ens']:.3f} | "
            f"ratio={out['ratio']:.3f} | "
            f"debt={out['debt']:.3f} | "
            f"dec={out['decision']}"
        )
        t += dt

# 1) ALTOS SOSTENIDOS (FV clara)
seq_rf_high  = [0.90] * 20
seq_cnn_high = [0.80] * 20

# 2) BAJOS SOSTENIDOS (no-shock claro)
seq_rf_low  = [0.10] * 20
seq_cnn_low = [0.20] * 20

# 3) NEUTROS SOSTENIDOS (0.5 → stale)
seq_rf_neutral  = [0.50] * 30
seq_cnn_neutral = [0.50] * 30

# 4) CONFLICTO: RF bajo, CNN alta (bigeminismo-style)
seq_rf_bige  = [0.15] * 20
seq_cnn_bige = [0.90] * 20

# 5) CONFLICTO: RF alta, CNN baja (ruido/artefacto)
seq_rf_ruido  = [0.90] * 20
seq_cnn_ruido = [0.15] * 20

run_seq("ALTOS SOSTENIDOS (FV)", seq_rf_high, seq_cnn_high)
run_seq("BAJOS SOSTENIDOS (NO-SHOCK)", seq_rf_low, seq_cnn_low)
run_seq("NEUTROS SOSTENIDOS (0.5 STALE)", seq_rf_neutral, seq_cnn_neutral)
run_seq("CONFLICTO CNN FLIPADA (BIGEMINISMO)", seq_rf_bige, seq_cnn_bige)
run_seq("CONFLICTO RF NERVIOSO (RUIDO)", seq_rf_ruido, seq_cnn_ruido)
