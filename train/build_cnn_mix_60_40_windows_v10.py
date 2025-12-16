#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_cnn_mix_60_40_windows_v10.py

Crea un dataset MIX para la CNN:

 - NO_SHOCK fácil  (de raw_v8p_X/y)
 - NO_SHOCK duro   (de cnn_noshock_hard_windows_v8.npz)
 - SHOCK           (de cnn_shock_windows_v10.npz)

Objetivo: ~60% NO_SHOCK (easy+hard) y ~40% SHOCK.

Salida:
  /Volumes/Crucial_X9/Proyecto/hope_pro/train/cnn_mix_60_40_windows_v10.npz
  -> X_mix: (N, 2000)
  -> y_mix: (N,)  con 0 = NO_SHOCK, 1 = SHOCK
"""

from pathlib import Path
import numpy as np

BASE = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train")

# ---- RUTAS ----
RAW_V8P_X = BASE / "raw_v8p_X.npy"
RAW_V8P_y = BASE / "raw_v8p_y.npy"

NS_HARD_PATH  = BASE / "cnn_noshock_hard_windows_v8.npz"
SHOCK_PATH    = BASE / "cnn_shock_windows_v10.npz"
OUT_MIX_PATH  = BASE / "cnn_mix_60_40_windows_v10.npz"

rng = np.random.default_rng(42)

# -------------------------
# 1) CARGAR NO_SHOCK FÁCIL
# -------------------------
print("📦 Cargando NO_SHOCK fácil (raw_v8p)...")
X_v8p = np.load(RAW_V8P_X)
y_v8p = np.load(RAW_V8P_y)

# Asegurar shape (N, 2000)
if X_v8p.ndim == 3 and X_v8p.shape[-1] == 1:
    X_v8p = X_v8p[..., 0]

if X_v8p.shape[1] != 2000:
    raise RuntimeError(f"❌ raw_v8p_X tiene longitud de ventana {X_v8p.shape[1]}, se esperaban 2000.")

# Etiquetas NO_SHOCK fáciles (asumimos 0 = NO_SHOCK)
idx_ns_easy = np.where(y_v8p == 0)[0]
X_ns_easy_all = X_v8p[idx_ns_easy]
y_ns_easy_all = np.zeros(len(idx_ns_easy), dtype=np.int8)

print(f"   NO_SHOCK fácil disponibles: {len(idx_ns_easy)}")

# -------------------------
# 2) CARGAR NO_SHOCK DURO
# -------------------------
print("📦 Cargando NO_SHOCK duro v8...")
ns_hard = np.load(NS_HARD_PATH)
X_ns_hard = ns_hard["X"]
y_ns_hard = ns_hard["y"]

if X_ns_hard.shape[1] != 2000:
    raise RuntimeError(f"❌ cnn_noshock_hard_windows_v8 tiene longitud de ventana {X_ns_hard.shape[1]}, se esperaban 2000.")

print(f"   NO_SHOCK duro disponibles: {X_ns_hard.shape[0]}")

# -------------------------
# 3) CARGAR SHOCK v10
# -------------------------
print("📦 Cargando SHOCK v10...")
sh = np.load(SHOCK_PATH)
X_shock = sh["X"]
y_shock = sh["y"]

if X_shock.shape[1] != 2000:
    raise RuntimeError(f"❌ cnn_shock_windows_v10 tiene longitud de ventana {X_shock.shape[1]}, se esperaban 2000.")

n_shock = int(np.sum(y_shock == 1))
print(f"   SHOCK disponibles: {n_shock}")

if n_shock == 0:
    raise RuntimeError("❌ No hay ventanas SHOCK en cnn_shock_windows_v10.npz")

# -------------------------
# 4) CALCULAR 60/40 GLOBAL
# -------------------------

# Queremos usar TODO el shock como 40% del dataset
n_shock_sel = n_shock
total_target = int(round(n_shock_sel / 0.4))  # total = shock / 0.4
n_ns_target  = total_target - n_shock_sel

n_ns_hard_avail = X_ns_hard.shape[0]
n_ns_easy_avail = X_ns_easy_all.shape[0]

print(f"\n🎯 Objetivo balance 60/40 (NS/SHOCK):")
print(f"   - SHOCK usados        : {n_shock_sel}")
print(f"   - NO_SHOCK objetivo   : {n_ns_target}")
print(f"   - NO_SHOCK hard avail : {n_ns_hard_avail}")
print(f"   - NO_SHOCK easy avail : {n_ns_easy_avail}")

if n_ns_target > (n_ns_hard_avail + n_ns_easy_avail):
    # no hay suficiente NO_SHOCK para 60/40 → ajustamos
    n_ns_target = n_ns_hard_avail + n_ns_easy_avail
    total_target = n_ns_target + n_shock_sel
    print(f"⚠️  Ajustando NO_SHOCK objetivo a {n_ns_target} (limitado por disponibilidad)")

# Reparto interno de NO_SHOCK: 50% hard, 50% easy (si hay)
n_ns_hard_sel = int(min(n_ns_target * 0.5, n_ns_hard_avail))
n_ns_easy_sel = n_ns_target - n_ns_hard_sel

if n_ns_easy_sel > n_ns_easy_avail:
    n_ns_easy_sel = n_ns_easy_avail
    n_ns_hard_sel = n_ns_target - n_ns_easy_sel
    n_ns_hard_sel = min(n_ns_hard_sel, n_ns_hard_avail)

print(f"\n📊 Selección final prevista:")
print(f"   - SHOCK          : {n_shock_sel}")
print(f"   - NO_SHOCK hard  : {n_ns_hard_sel}")
print(f"   - NO_SHOCK easy  : {n_ns_easy_sel}")

# -------------------------
# 5) SAMPLING
# -------------------------
# SHOCK -> usamos todos
idx_shock_sel = np.arange(n_shock)  # ya vienen todos como SHOCK

# NO_SHOCK hard
idx_hard_all = np.arange(n_ns_hard_avail)
idx_hard_sel = rng.choice(idx_hard_all, size=n_ns_hard_sel, replace=False)

# NO_SHOCK easy
idx_easy_all = np.arange(n_ns_easy_avail)
idx_easy_sel = rng.choice(idx_easy_all, size=n_ns_easy_sel, replace=False)

X_ns_hard_sel = X_ns_hard[idx_hard_sel]
y_ns_hard_sel = np.zeros(n_ns_hard_sel, dtype=np.int8)

X_ns_easy_sel = X_ns_easy_all[idx_easy_sel]
y_ns_easy_sel = np.zeros(n_ns_easy_sel, dtype=np.int8)

X_shock_sel = X_shock[idx_shock_sel]
y_shock_sel = np.ones(n_shock_sel, dtype=np.int8)

# -------------------------
# 6) CONCATENAR Y MEZCLAR
# -------------------------
X_mix = np.vstack([X_ns_hard_sel, X_ns_easy_sel, X_shock_sel])
y_mix = np.concatenate([y_ns_hard_sel, y_ns_easy_sel, y_shock_sel])

print(f"\n📦 Dataset MIX antes de barajar:")
print(f"   X_mix: {X_mix.shape}")
print(f"   y_mix: {y_mix.shape}")
print(f"   NO_SHOCK: {np.sum(y_mix == 0)} | SHOCK: {np.sum(y_mix == 1)}")

idx = np.arange(len(y_mix))
rng.shuffle(idx)
X_mix = X_mix[idx]
y_mix = y_mix[idx]

print(f"\n✅ Dataset MIX 60/40 listo:")
print(f"   X_mix: {X_mix.shape}")
print(f"   y_mix: {y_mix.shape}")
print(f"   NO_SHOCK: {np.sum(y_mix == 0)} | SHOCK: {np.sum(y_mix == 1)}")
print(f"   Proporción NO_SHOCK: {np.sum(y_mix == 0)/len(y_mix):.3f}")
print(f"   Proporción SHOCK   : {np.sum(y_mix == 1)/len(y_mix):.3f}")

np.savez_compressed(OUT_MIX_PATH, X=X_mix, y=y_mix)
print(f"\n💾 Guardado en: {OUT_MIX_PATH}")