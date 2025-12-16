import wfdb
import wfdb.processing as wp
import numpy as np
from pathlib import Path

# Raíz de las bases
DB_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet")
OUT_DIR = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset")
OUT_DIR.mkdir(exist_ok=True)

TARGET_FS = 250.0      # frecuencia unificada
WINDOW_S  = 2.0        # 2 s -> 500 muestras a 250 Hz

# ===============================
# LISTAS DE REGISTROS
# ===============================
# SHOCK MUY CLAROS (VF/VT REAL)
SHOCK_RECORDS = {
    "mitdb": ["207"],  # único shock real de MITDB (si quieres usarlo)
    "vfdb":  ["418", "419", "420", "421", "422", "423", "424", "425"],
    "sddb":  "ALL",
    "cudb":  "ALL",
}

# NO_SHOCK DUROS (parecen shock pero NO lo son)
NEG_HARD_RECORDS = {
    # --- MITDB ---
    "mitdb": [
        "100",   # sinusal rápido / limpio
        "102",   # marcapasos
        "107",   # marcapasos + ruido
        "200",   # bigeminismo ventricular
        "201",   # taquicardia sinusal / pacing
        "203",   # bigeminismo
        "205",   # PVCs frecuentes
        "207",   # AIVR / escape ventricular (no shock si NO lo usas como shock)
        "208",   # SVT
        "232",   # ritmo rápido no shock
        "234",   # ruido / variabilidad
    ],

    # --- EDB / ISQUEMIA ---
    "edb": [
        "e0105", "e0106",   # taquicardia sinusal + BR
        "e0612",            # isquemia ST-T severa
    ],

    # --- SVDB ---
    "svdb": [
        "sv100", "sv101",   # SVT 1:1 ultra-rápida
        "sv201", "sv203",   # MAT rápida
        "sv301", "sv302",   # Flutter 2:1 con aberrancia
    ],

    # --- AFDB ---
    "afdb": [
        "08405", "08455",   # AFIB RVR extrema
    ],

    # --- INSTARDB ---
    "instardb": [
        "i01",              # marcapasos complejo
    ],

    # --- AHA ---
    "ahadb": [
        "8001",             # TV lenta post-IMA / AIVR
    ],

    # --- CUDB / TORSADES PREVIA ---
    "cudb": [
        "c04",              # torsades antes de degenerar
    ],

    # --- TWADB ---
    "twadb": [
        "twa04",            # TWA sin FV real
    ],

    # --- NSRDB ---
    "nsrdb": [
        "16786",            # artefacto rítmico
    ],

    # --- FANTASIA ---
    "fantasia": [
        "f1o02",            # movimiento rítmico en sueño
    ],
}


def get_windows_from_record(db_path: Path, rec_name: str, label: int):
    """Lee un registro, remuestrea a 250 Hz y corta ventanas de 2 s."""
    rec = wfdb.rdrecord(str(db_path / rec_name))
    sig = rec.p_signal[:, 0]
    fs  = float(rec.fs)

    # Remuestrear a TARGET_FS si hace falta
    if abs(fs - TARGET_FS) > 1e-3:
        sig_resamp, _ = wp.resample_sig(sig, fs, TARGET_FS)
        sig = sig_resamp.astype(np.float32)
        fs  = TARGET_FS
    else:
        sig = sig.astype(np.float32)

    win_len = int(WINDOW_S * fs)  # 500 muestras a 250 Hz

    if len(sig) < win_len:
        return np.empty((0, win_len), dtype=np.float32), np.empty((0,), dtype=np.int8)

    windows = []
    labels = []

    for start in range(0, len(sig) - win_len, win_len):
        w = sig[start:start + win_len]
        if len(w) == win_len:
            windows.append(w)
            labels.append(label)

    if not windows:
        return np.empty((0, win_len), dtype=np.float32), np.empty((0,), dtype=np.int8)

    return np.stack(windows), np.array(labels, dtype=np.int8)


X_list = []
y_list = []

print("Extrayendo SHOCK...")

for db, records in SHOCK_RECORDS.items():
    db_path = DB_ROOT / db

    if not db_path.exists():
        print(f"⚠️  Base SHOCK no encontrada: {db_path} -> se ignora")
        continue

    # Soportar "ALL" = todos los .hea de la base
    if records == "ALL":
        record_list = sorted([p.stem for p in db_path.glob("*.hea")])
    else:
        record_list = records

    for rec in record_list:
        try:
            rec_path = db_path / rec
            if not (rec_path.with_suffix(".hea").exists() or rec_path.with_suffix(".dat").exists()):
                print(f"⚠️  Registro SHOCK no encontrado: {db}/{rec} -> se salta")
                continue

            print(f"  SHOCK -> {db}/{rec}")
            Xw, yw = get_windows_from_record(db_path, rec, label=1)
            if Xw is not None and len(Xw) > 0:
                X_list.append(Xw)
                y_list.append(yw)
        except Exception as e:
            print(f"⚠️  Error en SHOCK {db}/{rec}: {e} -> se continúa")
            continue

print("Extrayendo NO_SHOCK difíciles...")

for db, records in NEG_HARD_RECORDS.items():
    db_path = DB_ROOT / db

    if not db_path.exists():
        print(f"⚠️  Base NO_SHOCK no encontrada: {db_path} -> se ignora")
        continue

    for rec in records:
        try:
            rec_path = db_path / rec
            if not (rec_path.with_suffix(".hea").exists() or rec_path.with_suffix(".dat").exists()):
                print(f"⚠️  Registro NO_SHOCK no encontrado: {db}/{rec} -> se salta")
                continue

            print(f"  NO_SHOCK -> {db}/{rec}")
            Xw, yw = get_windows_from_record(db_path, rec, label=0)
            if Xw is not None and len(Xw) > 0:
                X_list.append(Xw)
                y_list.append(yw)
        except Exception as e:
            print(f"⚠️  Error en NO_SHOCK {db}/{rec}: {e} -> se continúa")
            continue


if not X_list:
    raise RuntimeError("No se han generado ventanas. Revisa las rutas y las bases.")

X = np.vstack(X_list)
y = np.concatenate(y_list)

np.save(OUT_DIR / "X_windows.npy", X)
np.save(OUT_DIR / "y_labels.npy", y)

print("✅ DATASET CRUDO CREADO")
print("X:", X.shape)
print("y:", y.shape)
print("   SHOCK:", np.sum(y == 1), "| NO_SHOCK difíciles:", np.sum(y == 0))
