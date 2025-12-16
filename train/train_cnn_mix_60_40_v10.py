import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split

# ============================
# RUTAS
# ============================
BASE_DIR  = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train")
DATA_PATH = BASE_DIR / "cnn_mix_60_40_windows_v10.npz"

MODEL_IN  = BASE_DIR / "models/pintos_shock_v9_cnn_noshock_guardian_hard.keras"
MODEL_OUT = BASE_DIR / "models/pintos_shock_v10_cnn_mix_60_40.keras"

# ============================
# CARGA DATASET MIX 60/40
# ============================
print("📦 Cargando dataset MIX 60/40...")

data = np.load(DATA_PATH)
X = data["X"]          # (N, 2000)
y = data["y"]          # (N,)

print("X:", X.shape, "y:", y.shape)
print("Etiquetas únicas:", np.unique(y))

# ----------------------------
# NORMALIZACIÓN POR VENTANA
# ----------------------------
# X: (N, 2000) -> float32
X = X.astype(np.float32)

# media y std por ventana (eje=1 -> 2000 muestras)
mean = X.mean(axis=1, keepdims=True)
std  = X.std(axis=1, keepdims=True)

# evitar división por cero
std[std < 1e-6] = 1e-6

X = (X - mean) / std

# clipping suave para evitar outliers locos
X = np.clip(X, -5.0, 5.0)

# canal para CNN
X = X[..., np.newaxis]   # (N, 2000, 1)

# etiquetas a float32
y = y.astype(np.float32)

# ----------------------------
# CHEQUEO NaN / Inf
# ----------------------------
nan_count = np.isnan(X).sum()
inf_count = np.isinf(X).sum()
print(f"NaNs en X: {nan_count} | Infs en X: {inf_count}")

if nan_count > 0 or inf_count > 0:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print("   → Reemplazados NaN/Inf por 0.0")

# Split train/val estratificado
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train:", X_train.shape, "Val:", X_val.shape)
print("NO_SHOCK (0):", np.sum(y == 0), "| SHOCK (1):", np.sum(y == 1))

# ============================
# CARGA MODELO BASE
# ============================
print("\n🧠 Cargando modelo base v9 (NO_SHOCK guardian hard)...")
model = tf.keras.models.load_model(MODEL_IN)
print("Salidas del modelo:", model.output_names)

# congelar todas menos últimas 10
for layer in model.layers[:-10]:
    layer.trainable = False
for layer in model.layers[-10:]:
    layer.trainable = True

print("\nCapas entrenables:")
for layer in model.layers:
    print(f"  {layer.name:30s} trainable={layer.trainable}")

# ============================
# COMPILAR (LR más bajo)
# ============================
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)

model.compile(
    optimizer=optimizer,
    loss={
        "shock": "binary_crossentropy",
        "tipo": "mse",
    },
    loss_weights={
        "shock": 1.0,
        "tipo": 0.0,   # tipo no cuenta, solo para mantener la firma
    },
    metrics={
        "shock": ["accuracy"],
    },
)

# Targets para 'tipo': todo ceros (no se usa)
y_tipo_train = np.zeros((len(y_train), 4), dtype=np.float32)
y_tipo_val   = np.zeros((len(y_val), 4), dtype=np.float32)

# ============================
# ENTRENAMIENTO
# ============================
print("\n🏋️ Fine-tuning CNN MIX 60/40 v10...")

callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_shock_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        mode="min",      # 👈 IMPORTANTE: queremos minimizar la loss
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_shock_loss",
        patience=3,
        mode="min",      # 👈 también aquí, por claridad
        restore_best_weights=True,
        verbose=1,
    ),
]

history = model.fit(
    X_train,
    {"shock": y_train, "tipo": y_tipo_train},
    validation_data=(X_val, {"shock": y_val, "tipo": y_tipo_val}),
    epochs=10,
    batch_size=128,
    verbose=1,
    callbacks=callbacks,
)

# ============================
# GUARDAR MODELO
# ============================
model.save(MODEL_OUT)
print("\n✅ Modelo MIX 60/40 v10 guardado en:")
print(MODEL_OUT)