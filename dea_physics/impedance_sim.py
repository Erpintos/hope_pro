# dea_physics/impedance_sim.py
import numpy as np


def get_simulated_impedance(window_idx: int, total_windows: int) -> float:
    """
    Escenario simulado:

    0–10%   → Parches al aire (PADS_OFF)         → ~999 Ω
    10–15%  → Colocación / mal contacto          → 140–320 Ω
    15–95%  → Contacto OK                         → 70–100 Ω aprox
    95–100% → Se despega un parche (PADS_OFF)    → ~999 Ω
    """

    # 0) Parches no colocados
    if window_idx < total_windows * 0.10:
        return 999.0

    # 1) Fase de colocación errática
    if window_idx < total_windows * 0.15:
        return float(np.random.uniform(140, 320))

    # 2) Final: se despega
    if window_idx > total_windows * 0.95:
        return 999.0

    # 3) Zona estable: paciente conectado
    base = 80.0
    noise = np.random.normal(0.0, 5.0)
    return float(base + noise)