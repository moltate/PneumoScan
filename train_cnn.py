import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

# ─────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────
IMG_SIZE   = 224
BATCH_SIZE = 32       # was 16 — larger batches = more stable gradients
EPOCHS_1   = 15       # Phase 1: train head only
EPOCHS_2   = 25       # Phase 2: fine-tune top layers (early stopping will cut this short)
FINETUNE_FROM = 100   # unfreeze MobileNetV2 layers from this index onwards

train_dir = "dataset/train"

# ─────────────────────────────────────────
#  DATASETS
# ─────────────────────────────────────────
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Classes:", class_names)   # should be ['NORMAL', 'PNEUMONIA']

# ─────────────────────────────────────────
#  CLASS WEIGHTS  (handles imbalanced data)
# ─────────────────────────────────────────
# Count samples per class
label_counts = np.zeros(2, dtype=np.int64)
for _, labels in train_ds:
    for lbl in labels.numpy():
        label_counts[int(lbl)] += 1

total = label_counts.sum()
class_weight = {
    i: total / (2.0 * count)
    for i, count in enumerate(label_counts)
}
print(f"Class counts : {dict(zip(class_names, label_counts))}")
print(f"Class weights: {class_weight}")

# ─────────────────────────────────────────
#  PERFORMANCE TUNING
# ─────────────────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)

# ─────────────────────────────────────────
#  MODEL BUILDING
# ─────────────────────────────────────────
inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# --- Rescaling (baked into the model so inference is consistent) ---
x = layers.Rescaling(1./255)(inputs)

# --- Data Augmentation (only active during training) ---
x = layers.RandomFlip("horizontal")(x)
x = layers.RandomRotation(0.05)(x)
x = layers.RandomZoom(0.1)(x)
x = layers.RandomContrast(0.1)(x)

# --- Base model (frozen for Phase 1) ---
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

x = base_model(x, training=False)

# --- Classifier head ---
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs)
model.summary()

# ─────────────────────────────────────────
#  PHASE 1 — Train head only
# ─────────────────────────────────────────
print("\n" + "="*50)
print("PHASE 1: Training classifier head (base frozen)")
print("="*50)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Recall(name="sensitivity"),
        tf.keras.metrics.Precision(name="precision"),
    ]
)

callbacks_phase1 = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        patience=5,
        mode="max",
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_phase1.keras",
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    )
]

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_1,
    class_weight=class_weight,
    callbacks=callbacks_phase1
)

# ─────────────────────────────────────────
#  PHASE 2 — Fine-tune top layers of MobileNetV2
# ─────────────────────────────────────────
print("\n" + "="*50)
print(f"PHASE 2: Fine-tuning from layer {FINETUNE_FROM} of MobileNetV2")
print("="*50)

base_model.trainable = True

# Freeze all layers before FINETUNE_FROM
for layer in base_model.layers[:FINETUNE_FROM]:
    layer.trainable = False

print(f"Trainable layers: {sum(1 for l in base_model.layers if l.trainable)} / {len(base_model.layers)}")

# Use a much lower LR to avoid destroying pretrained weights
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Recall(name="sensitivity"),
        tf.keras.metrics.Precision(name="precision"),
    ]
)

callbacks_phase2 = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        patience=7,
        mode="max",
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=4,
        min_lr=1e-7,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_phase2.keras",
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    )
]

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_2,
    class_weight=class_weight,
    callbacks=callbacks_phase2
)

# ─────────────────────────────────────────
#  SAVE FINAL MODEL
# ─────────────────────────────────────────
if not os.path.exists("models"):
    os.makedirs("models")

model.save("models/pneumonia_model.keras")
print("\nFinal model saved → models/pneumonia_model.keras")

# ─────────────────────────────────────────
#  QUICK VALIDATION SUMMARY
# ─────────────────────────────────────────
print("\n--- Final validation metrics ---")
results = model.evaluate(val_ds, verbose=0)
metric_names = model.metrics_names
for name, val in zip(metric_names, results):
    print(f"  {name}: {val:.4f}")
