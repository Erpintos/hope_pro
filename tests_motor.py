#!/usr/bin/env python3
# tests_motor.py
from HybridEngine import HybridEngine

def run_test(name, seq_rf, seq_cnn):
    print(f"\n===== {name} =====")
    engine = HybridEngine()
    for i, (p_rf, p_cnn) in enumerate(zip(seq_rf, seq_cnn)):
        p_ens, debt, shock, stale = engine.update(p_rf, p_cnn)
        print(f"t={i:02d} | rf={p_rf:.2f} cnn={p_cnn:.2f} | ens={p_ens:.3f} | debt={debt:.3f} | shock={shock} | stale={stale}")

# 1) Sostenido alto
seq_rf_high  = [0.90] * 20
seq_cnn_high = [0.80] * 20

# 2) Sostenido bajo
seq_rf_low  = [0.10] * 20
seq_cnn_low = [0.20] * 20

# 3) Sostenido neutro (0.5 viejo problema)
seq_rf_neutral  = [0.50] * 30
seq_cnn_neutral = [0.50] * 30

run_test("TEST: ALTOS SOSTENIDOS", seq_rf_high, seq_cnn_high)
run_test("TEST: BAJOS SOSTENIDOS", seq_rf_low, seq_cnn_low)
run_test("TEST: NEUTROS SOSTENIDOS", seq_rf_neutral, seq_cnn_neutral)
