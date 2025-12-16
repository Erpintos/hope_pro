#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from pintos_v10 import compute_sampen_v10

# ==============================================================================
# TEST SINTÉTICO – SAMPEN – Pintos V10
# ==============================================================================

def print_header():
    print("")
    print("=" * 80)
    print("TEST SINTÉTICO – SAMPEN – Pintos V10")
    print("=" * 80)

def print_case_title(title: str):
    print("-" * 80)
    print(f"Caso: {title}")
    print("-" * 80)

def print_sampen_result(result: dict, extra_info: dict | None = None):
    sampen = result.get("sampen", None)
    m = result.get("m", None)
    r = result.get("r", None)
    n_points = result.get("n_points", None)
    sigma_input = result.get("sigma_input_mv", None)
    matches_m = result.get("matches_m", None)
    matches_m1 = result.get("matches_m1", None)
    is_valid = result.get("is_valid", None)
    flags = result.get("flags", [])

    print(f"n_points          : {n_points}")
    print(f"sigma_input_mv    : {sigma_input}")
    print(f"m                 : {m}")
    print(f"r                 : {r}")
    print(f"matches_m         : {matches_m}")
    print(f"matches_m1        : {matches_m1}")
    print("")
    print(f"SAMPEN            : {sampen}")
    print(f"Es válida la ventana?: {is_valid}")
    if flags:
        print(f"Flags             : {', '.join(flags)}")
    else:
        print("Flags             : -")

    if extra_info:
        for k, v in extra_info.items():
            print(f"{k:<18}: {v}")
    print("")

def main():
    print_header()

    # Usamos siempre el mismo tamaño base
    N = 1000

    # -------------------------------------------------------------------------
    # 1) Señal plana (0 mV) -> varianza muy baja, SAMPEN inválido
    # -------------------------------------------------------------------------
    print_case_title("1) Señal plana (0 mV)")
    sig_flat = np.zeros(N, dtype=float)
    res_flat = compute_sampen_v10(sig_flat, m=2, r_factor=0.20)
    print_sampen_result(res_flat)

    # -------------------------------------------------------------------------
    # 2) Señal casi periódica (seno + pequeña variación)
    #    Esperamos SAMPEN bajo (baja complejidad)
    # -------------------------------------------------------------------------
    print_case_title("2) Señal casi periódica (baja complejidad)")
    t = np.linspace(0, 4*np.pi, N)
    sig_periodic = 0.8 * np.sin(2 * np.pi * 2 * t)  # seno dominante
    sig_periodic += 0.05 * np.sin(2 * np.pi * 7 * t)  # pequeña modulación
    res_periodic = compute_sampen_v10(sig_periodic, m=2, r_factor=0.20)
    print_sampen_result(res_periodic)

    # -------------------------------------------------------------------------
    # 3) Señal mixta: tramo periódico + tramo con ruido moderado
    #    Esperamos SAMPEN intermedio (más complejo que el periódico puro)
    # -------------------------------------------------------------------------
    print_case_title("3) Señal mixta (periódico + ruido moderado)")
    sig_mixed = np.copy(sig_periodic)
    # en la segunda mitad añadimos ruido moderado
    sig_mixed[N//2:] += 0.25 * np.random.randn(N - N//2)
    res_mixed = compute_sampen_v10(sig_mixed, m=2, r_factor=0.20)
    print_sampen_result(res_mixed)

    # -------------------------------------------------------------------------
    # 4) Ruido blanco gaussiano puro (alta complejidad)
    #    Esperamos SAMPEN más alto que en los casos anteriores
    # -------------------------------------------------------------------------
    print_case_title("4) Ruido blanco gaussiano (alta complejidad)")
    sig_noise = np.random.randn(N)
    res_noise = compute_sampen_v10(sig_noise, m=2, r_factor=0.20)
    print_sampen_result(res_noise)

    # -------------------------------------------------------------------------
    # 5) Señal con patrones cambiantes (bloques con diferente dinámica)
    #    Baja complejidad local, pero cambios entre bloques -> SAMPEN medio/alto
    # -------------------------------------------------------------------------
    print_case_title("5) Señal con bloques de dinámica cambiante")
    sig_blocks = np.zeros(N, dtype=float)
    blk = N // 4

    # Bloque 1: seno suave
    t1 = np.linspace(0, 2*np.pi, blk)
    sig_blocks[0:blk] = 0.6 * np.sin(2 * np.pi * 2 * t1)

    # Bloque 2: seno + ruido leve
    t2 = np.linspace(0, 2*np.pi, blk)
    sig_blocks[blk:2*blk] = 0.6 * np.sin(2 * np.pi * 4 * t2) + 0.1 * np.random.randn(blk)

    # Bloque 3: ruido blanco más fuerte
    sig_blocks[2*blk:3*blk] = 0.4 * np.random.randn(blk)

    # Bloque 4: señal tipo “escalones”
    steps = np.repeat([ -0.5, 0.0, 0.5, 0.0 ], blk // 4 + 1)[:blk]
    sig_blocks[3*blk:] = steps

    res_blocks = compute_sampen_v10(sig_blocks, m=2, r_factor=0.20)
    print_sampen_result(res_blocks)

    print("=" * 80)
    print("FIN – TEST SINTÉTICO SAMPEN – Pintos V10")
    print("=" * 80)
    print("")

if __name__ == "__main__":
    main()