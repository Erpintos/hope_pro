#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_cnn_mix_60_40_windows_v10.py

Crea un dataset MIX para la CNN:
    - 60% NO_SHOCK  (fáciles + duros)
    - 40% SHOCK

Detecta automáticamente los ficheros *.npz de ventanas:
    - NO_SHOCK: nombres que contienen "noshock"
    - NO_SHOCK duro: además contienen "hard"
    - SHOCK: nombres que contienen "shock" PERO NO "noshock"
"""

from pathlib import Path
import numpy as np

# Raíz del proyecto y carpeta de train
PROJECT_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro")
BASE_DIR = PROJECT_ROOT / "train"

OUT_PATH = BASE_DIR / "cnn_mix_60_40_windows_v10.npz"

rng = np.random.default_rng(42)

def load_npz(path: Path):
    d = np.load(path)
    X = d["X"]
    y = d["y"]
    return X, y

print("🔎 Buscando NPZ de CNN con ventanas...")
all_npz = list(PROJECT_ROOT.glob("**/cnn*windows*.npz"))

if not all_npz:
    raise RuntimeError("❌ No se ha encontrado NINGÚN fichero cnn*windows*.npz en el proyecto.")

print("   Encontrados:")
for p in all_npz:
    print("   -", p.relative_to(PROJECT_ROOT))

# Clasificación por nombre
ns_easy_files = []
ns_hard_files = []
shock_files   = []

for p in all_npz:
    name = p.name.lower()
    if "noshock" in name:
        if "hard" in name:
            ns_hard_files.append(p)
        else:
            ns_easy_files.append(p)
    elif "shock" in name:
        # evitar que entre algo tipo "noshock"
        shock_files.append(p)

print("\n📂 Clasificación:")
print("   NO_SHOCK fáciles :", [p.name for p in ns_easy_files] or ["(ninguno)"])
print("   NO_SHOCK duros   :", [p.name for p in ns_hard_files] or ["(ninguno)"])
print("   SHOCK            :", [p.name for p in shock_files]   or ["(ninguno)"])

if not ns_easy_files and not ns_hard_files:
    raise RuntimeError("❌ No se han encontrado NPZ de NO_SHOCK (con 'noshock' en el nombre).")

if not shock_files:
    raise RuntimeError("❌ No se han encontrado NPZ de SHOCK (con 'shock' pero sin 'noshock' en el nombre).")

# ---------------------------
# Cargar NO_SHOCK (fácil + duro)
# ---------------------------
print("\n📦 Cargando NO_SHOCK (fácil + duro)...")
X_ns_list = []
y_ns_list = []

for p in ns_easy_files + ns_hard_files:
    print(f"   Leyendo NO_SHOCK -> {p.name}")
    Xp, yp = load_npz(p)
    X_ns_list.append(Xp)
    y_ns_list.append(yp)

X_ns_all = np.concatenate(X_ns_list, axis=0)
y_ns_all = np.concatenate(y_ns_list, axis=0)

# Nos aseguramos que son realmente 0 (NO_SHOCK)
# Si hubiera alguno distinto, lo dejamos pero avisamos
unique_ns = np.unique(y_ns_all)
print(f"   Etiquetas únicas NO_SHOCK: {unique_ns}")

# ---------------------------
# Cargar SHOCK
# ---------------------------
print("\n📦 Cargando SHOCK...")
X_sh_list = []
y_sh_list = []

for p in shock_files:
    print(f"   Leyendo SHOCK -> {p.name}")
    Xp, yp = load_npz(p)
    X_sh_list.append(Xp)
    y_sh_list.append(yp)

X_shock = np.concatenate(X_sh_list, axis=0)
y_shock = np.concatenate(y_sh_list, axis=0)

unique_sh = np.unique(y_shock)
print(f"   Etiquetas únicas SHOCK: {unique_sh}")

# ---------------------------
# Comprobación de longitudes
# ---------------------------
if X_ns_all.shape[1] != X_shock.shape[1]:
    raise RuntimeError(
        f"❌ Longitud de ventana distinta entre NO_SHOCK ({X_ns_all.shape[1]}) "
        f"y SHOCK ({X_shock.shape[1]})."
    )

n_ns = len(y_ns_all)
n_sh = len(y_shock)
print(f"\n📊 Conteos originales:")
print(f"   NO_SHOCK total: {n_ns}")
print(f"   SHOCK total   : {n_sh}")

# ---------------------------
# Balance 60/40
# ---------------------------
# 0.6 * total = nº NO_SHOCK
# 0.4 * total = nº SHOCK
# total_base = min(n_ns / 0.6, n_sh / 0.4) garantiza que no nos excedemos
# ---------------------------
total_base = min(n_ns / 0.6, n_sh / 0.4)

n_ns_sel = int(total_base * 0.6)
n_sh_sel = int(total_base * 0.4)

n_ns_sel = min(n_ns_sel, n_ns)
n_sh_sel = min(n_sh_sel, n_sh)

print(f"\n🎯 Objetivo MIX 60/40:")
print(f"   Seleccionaremos NO_SHOCK: {n_ns_sel}")
print(f"   Seleccionaremos SHOCK   : {n_sh_sel}")

idx_ns = np.arange(n_ns)
idx_sh = np.arange(n_sh)

sel_ns = rng.choice(idx_ns, size=n_ns_sel, replace=False)
sel_sh = rng.choice(idx_sh, size=n_sh_sel, replace=False)

X_sel = np.concatenate([X_ns_all[sel_ns], X_shock[sel_sh]], axis=0)
y_sel = np.concatenate([y_ns_all[sel_ns], y_shock[sel_sh]], axis=0)

idx_mix = rng.permutation(len(y_sel))
X_sel = X_sel[idx_mix]
y_sel = y_sel[idx_mix]

print("\n✅ Dataset MIX 60/40 creado:")
print("   X:", X_sel.shape)
print("   y:", y_sel.shape)
print("   NO_SHOCK:", int(np.sum(y_sel == 0)), "| SHOCK:", int(np.sum(y_sel == 1)))

np.savez_compressed(OUT_PATH, X=X_sel, y=y_sel)

print(f"\n💾 Guardado en: {OUT_PATH}")
