import numpy as np
import wfdb
import joblib
import tensorflow as tf
from pathlib import Path
import importlib.util

# ============================
# CARGA DIRECTA DEL EXTRACTOR V7
# ============================
EXTRACTOR_PATH = "/Volumes/Crucial_X9/Proyecto/hope_pro/dea_core/extractor_features_v7.py"

spec = importlib.util.spec_from_file_location("extractor_features_v7", EXTRACTOR_PATH)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7
FEATURE_NAMES_V7 = extractor.FEATURE_NAMES_V7

# ============================
# RUTAS MODELOS
# ============================
CNN_MODEL_PATH = "/Volumes/Crucial_X9/Proyecto/hope_pro/train/models/pintos_shock_v8_cnn_shock_guardian.keras"
RF_MODEL_PATH  = "/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset/rf_shock_model_70_30.joblib"
DB_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet")

# ============================
# REGISTROS DE TEST
# ============================
TEST_RECORDS = [
    ("mitdb", "100"),      # Ritmo normal
    ("mitdb", "207"),      # VFL / VA
    ("vfdb",  "418"),      # FV
    ("vfdb",  "426"),      # Control
    ("edb",   "e0612"),    # Isquemia chunga
]

WIN_LEN = 2000   # 8 s a 250 Hz (2000 muestras)

# ============================
# CARGA MODELOS
# ============================
print("📦 Cargando modelos...")
cnn = tf.keras.models.load_model(CNN_MODEL_PATH)
rf  = joblib.load(RF_MODEL_PATH)

print(f"📊 RF configurado para {rf.n_features_in_} features")
print(f"📊 Extractor V7 produce {len(FEATURE_NAMES_V7)} features")

if rf.n_features_in_ != len(FEATURE_NAMES_V7):
    print(f"⚠️  WARNING: Mismatch! RF={rf.n_features_in_}, V7={len(FEATURE_NAMES_V7)}")
    print(f"   Asegúrate de que el RF fue entrenado con exactamente {len(FEATURE_NAMES_V7)} features")

print("\n📋 LISTA COMPLETA DE 28 FEATURES:")
for i, name in enumerate(FEATURE_NAMES_V7):
    print(f"  {i:2d}: {name}")

# ============================
# NORMALIZACIÓN MANUAL SIMPLE
# ============================
def normalize_features_manual(feats: np.ndarray) -> np.ndarray:
    """
    Normalización muy básica: centrado y escalado por desviación estándar global.
    No es clínico, pero suficiente para que RF funcione en este test.
    """
    feats = np.asarray(feats, dtype=np.float32)
    mu = np.mean(feats)
    sigma = np.std(feats) + 1e-6
    return (feats - mu) / sigma

# ============================
# REGLA CV8
# ============================
def decision_cv8(p_cnn: float, p_rf: float) -> str:
    if p_cnn < 0.5:
        return "NO_SHOCK"
    if p_cnn >= 0.5 and p_rf >= 0.85:
        return "SHOCK"
    if p_cnn >= 0.5 and p_rf < 0.85:
        return "SHOCK_DEBIL"
    return "NO_SHOCK"

# ============================
# TEST COMPLETO
# ============================
print("\n" + "="*70)
print("🧠 TEST CNN + RF (28 FEATURES) + CV8")
print("="*70)

results = []

for db, rec in TEST_RECORDS:
    print(f"\n🔬 [{db}/{rec}]")

    try:
        # --------- CARGA SEÑAL ---------
        record = wfdb.rdrecord(str(DB_ROOT / db / rec))
        sig = record.p_signal[:, 0]
        fs = record.fs

        if len(sig) < WIN_LEN:
            print(f"   ⚠️  Señal muy corta: {len(sig)} muestras")
            continue

        w = sig[:WIN_LEN].astype(np.float32)

        # --------- CNN ---------
        w_norm = (w - np.mean(w)) / (np.std(w) + 1e-9)
        w_cnn = w_norm.reshape(1, WIN_LEN, 1)
        cnn_output = cnn.predict(w_cnn, verbose=0)

        if isinstance(cnn_output, list):
            # Caso modelo con múltiples salidas (shock, tipo, etc)
            # asumimos que la primera salida es shock, shape (1, 1)
            p_cnn = float(cnn_output[0][0][0])
        elif cnn_output.shape[-1] > 1:
            # Salida tipo softmax 2 clases
            p_cnn = float(cnn_output[0][1])
        else:
            # Salida binaria (sigmoide)
            p_cnn = float(cnn_output[0][0])

        # --------- RF (28 FEATURES) ---------
        feats, _ = compute_features_v7(w, fs)
        if feats is None:
            print("   ⚠️  No se pudieron extraer features V7 (feats=None)")
            continue

        feats = np.asarray(feats, dtype=np.float32)

        if len(feats) != rf.n_features_in_:
            print(f"   ⚠️  Features: {len(feats)} vs RF espera: {rf.n_features_in_}")
            if len(feats) > rf.n_features_in_:
                feats = feats[:rf.n_features_in_]
            else:
                padded = np.zeros(rf.n_features_in_, dtype=np.float32)
                padded[:len(feats)] = feats
                feats = padded

        feats_norm = normalize_features_manual(feats)

        probas = rf.predict_proba(feats_norm.reshape(1, -1))[0]
        classes = rf.classes_

        if len(classes) == 2:
            idx_shock = list(classes).index(1)
            p_rf = float(probas[idx_shock])
        elif len(classes) == 1:
            p_rf = 1.0 if classes[0] == 1 else 0.0
        else:
            p_rf = float(probas[-1])

        # --------- DECISIÓN CV8 ---------
        decision = decision_cv8(p_cnn, p_rf)
        print(f"   🤖 CNN: {p_cnn:.4f} | RF: {p_rf:.4f} | CV8: {decision}")

        results.append({
            "db": db,
            "rec": rec,
            "p_cnn": p_cnn,
            "p_rf": p_rf,
            "decision": decision,
        })

        # Features clave para mitdb/207, si quieres mirar algo
        if db == "mitdb" and rec == "207":
            print(f"\n   📊 Features clave para {db}/{rec}:")
            key_indices = [0, 1, 2, 13, 14, 27]
            for idx in key_indices:
                if idx < len(FEATURE_NAMES_V7):
                    fname = FEATURE_NAMES_V7[idx]
                    fval = feats[idx]
                    print(f"      {fname:20s}: {fval:.4f}")

    except Exception as e:
        print(f"   ❌ Error procesando {db}/{rec}: {e}")
        import traceback
        traceback.print_exc()

# ============================
# RESUMEN FINAL
# ============================
print("\n" + "="*70)
print("📊 RESUMEN DE RESULTADOS")
print("="*70)

for r in results:
    color = "🟢" if "NO_SHOCK" in r["decision"] else "🔴" if "SHOCK" in r["decision"] else "🟡"
    print(f"{color} {r['db']}/{r['rec']:8s} | CNN:{r['p_cnn']:6.4f} | RF:{r['p_rf']:6.4f} | {r['decision']}")

print("\n✅ Test completado")
