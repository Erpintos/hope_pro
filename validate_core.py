# validate_core.py
import os
import numpy as np
import wfdb
from typing import Dict, Callable, List, Tuple

# ---------------------------
#  Utilidades básicas
# ---------------------------

# Símbolos de latidos que consideramos "válidos"
DEFAULT_BEAT_SYMBOLS = set([
    'N', 'L', 'R', 'V', 'A', 'a', 'S', 'F', '/', 'Q',
    'e', 'j', 'J', 'E', 'f'
])


def discover_records(base_path: str, prefix: str | None = None) -> List[str]:
    """
    Busca todos los registros en una carpeta local (descargada con wfdb.dl_database).
    Usa ficheros .hea o .dat para sacar el nombre de registro.
    """
    files = [f for f in os.listdir(base_path)
             if f.endswith('.hea') or f.endswith('.dat')]
    recs = set(os.path.splitext(f)[0] for f in files)
    if prefix is not None:
        recs = {r for r in recs if r.startswith(prefix)}
    return sorted(recs)


def load_record_local(
    base_path: str,
    rec_id: str,
    beat_symbols: set[str] | None = None,
    ann_exts: Tuple[str, ...] = ("atr", "qrs", "fqrs", "ecg")
):
    """
    Carga un registro local (señal + anotaciones de latidos).
    - Prueba varias extensiones de anotación: atr, qrs, fqrs, ecg.
    - Filtra por beat_symbols si se da (si no, coge todos los latidos).
    """
    if beat_symbols is None:
        beat_symbols = DEFAULT_BEAT_SYMBOLS

    base = os.path.join(base_path, rec_id)

    # Señal
    rec = wfdb.rdrecord(base)
    fs = rec.fs
    ecg = rec.p_signal[:, 0].astype(float)

    # Anotaciones
    ann = None
    used_ext = None
    for ext in ann_exts:
        try:
            ann = wfdb.rdann(base, ext)
            used_ext = ext
            break
        except Exception:
            continue

    if ann is None:
        raise RuntimeError(f"No se encontraron anotaciones para {rec_id} en {base_path}")

    beats = [
        int(s) for s, sym in zip(ann.sample, ann.symbol)
        if (sym in beat_symbols)
    ]
    beats = np.array(beats, dtype=int)
    return ecg, fs, beats, used_ext


def eval_detector(
    peaks_pred: np.ndarray,
    peaks_true: np.ndarray,
    tol_ms: float,
    fs: float
):
    tol_samp = int(round(tol_ms * fs / 1000.0))
    TP = 0
    FP = 0
    true_used = np.zeros(len(peaks_true), dtype=bool)

    for p in peaks_pred:
        if len(peaks_true) == 0:
            FP += 1
            continue

        diffs = np.abs(peaks_true - p)
        idx = np.argmin(diffs)
        if diffs[idx] <= tol_samp:
            if not true_used[idx]:
                TP += 1
                true_used[idx] = True
            else:
                FP += 1
        else:
            FP += 1

    FN = np.sum(~true_used)

    Se = TP / (TP + FN + 1e-12)
    PP = TP / (TP + FP + 1e-12)
    F1 = 2 * Se * PP / (Se + PP + 1e-12)

    return TP, FP, FN, Se, PP, F1


# ---------------------------
#  Validación genérica
# ---------------------------

def run_db_validation(
    base_path: str,
    record_ids: List[str] | None,
    detectors: Dict[str, Callable[[np.ndarray, float], np.ndarray]],
    db_name: str,
    tol_ms: float = 80.0,
    beat_symbols: set[str] | None = None,
    ann_exts: Tuple[str, ...] = ("atr", "qrs", "fqrs", "ecg")
):
    """
    Valida un conjunto de detectores sobre una base local.
    - base_path: carpeta (p.ej. 'mitdb', 'qtdb', 'edb', 'nstdb', 'fantasia', 'incartdb')
    - record_ids: lista de registros; si es None, se descubren automáticamente
    - detectors: dict { nombre : función(ecg, fs) -> peaks }
    """

    if beat_symbols is None:
        beat_symbols = DEFAULT_BEAT_SYMBOLS

    # Descubrir registros si no se pasan
    if record_ids is None:
        # QTDB: solo "sel*"
        if os.path.basename(base_path) == "qtdb":
            recs = discover_records(base_path, prefix="sel")
        else:
            recs = discover_records(base_path)
    else:
        recs = record_ids

    print(f"=== VALIDACIÓN EN {base_path} [{db_name}] ===\n")

    # Acumuladores globales
    global_TP = {name: 0 for name in detectors.keys()}
    global_FP = {name: 0 for name in detectors.keys()}
    global_FN = {name: 0 for name in detectors.keys()}

    for rec_id in recs:
        print(f">> {rec_id}")
        try:
            ecg, fs, r_true, used_ext = load_record_local(
                base_path,
                rec_id,
                beat_symbols=beat_symbols,
                ann_exts=ann_exts
            )
        except Exception as e:
            print(f"  ⚠️  No se pudo cargar {rec_id}: {e}")
            continue

        # Por si quieres ver qué anotador se usó:
        # print(f"   (anotador = {used_ext})")

        for name, fn in detectors.items():
            try:
                peaks = fn(ecg, fs)
            except Exception as e:
                print(f"  [{name}] ERROR: {e}")
                continue

            TP, FP, FN, Se, PP, F1 = eval_detector(peaks, r_true, tol_ms, fs)

            global_TP[name] += TP
            global_FP[name] += FP
            global_FN[name] += FN

            print(
                f"  {name:10s} Se={Se*100:6.2f}%  "
                f"PP={PP*100:6.2f}%  F1={F1*100:7.3f}"
            )

        print()

    # Resumen global
    print("=== GLOBAL ===")
    for name in detectors.keys():
        TP = global_TP[name]
        FP = global_FP[name]
        FN = global_FN[name]
        if TP + FN == 0:
            Se = 0.0
        else:
            Se = TP / (TP + FN + 1e-12)
        if TP + FP == 0:
            PP = 0.0
        else:
            PP = TP / (TP + FP + 1e-12)
        if Se + PP == 0:
            F1 = 0.0
        else:
            F1 = 2 * Se * PP / (Se + PP + 1e-12)

        print(
            f"{name:10s} Se={Se*100:6.2f}%  "
            f"PP={PP*100:6.2f}%  F1={F1*100:7.3f}"
        )