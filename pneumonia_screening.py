"""
Pneumonia Screening Model — Home Assignment II
Guangzhou Women & Children's Medical Center CXR Dataset
Uses EfficientNetB0 transfer learning with clinically-motivated threshold selection.

Requirements:
    pip install tensorflow scikit-learn matplotlib seaborn kaggle

Dataset download (run once):
    kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
    unzip chest-xray-pneumonia.zip -d ./data
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, applications
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report, f1_score
)
from sklearn.utils.class_weight import compute_class_weight

# ─────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────
DATA_DIR   = Path("./data/chest_xray")  # adjust if needed
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
EPOCHS_FT  = 5   # fine-tuning frozen backbone
EPOCHS_UF  = 10  # fine-tuning unfrozen top layers
SEED       = 42
TARGET_RECALL = 0.90  # clinical target: catch ≥90% of pneumonia cases

# ─────────────────────────────────────────────
# 1. DATA LOADING & AUGMENTATION
# ─────────────────────────────────────────────

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR / "train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode='rgb',
    seed=SEED,
    shuffle=True
)

# The provided val set is tiny (16 images) — we use it for early stopping only
val_gen = val_datagen.flow_from_directory(
    DATA_DIR / "val",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode='rgb',
    seed=SEED,
    shuffle=False
)

test_gen = val_datagen.flow_from_directory(
    DATA_DIR / "test",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode='rgb',
    seed=SEED,
    shuffle=False
)

# Class mapping: NORMAL=0, PNEUMONIA=1
print("Class indices:", train_gen.class_indices)
print(f"Train: {train_gen.samples} | Val: {val_gen.samples} | Test: {test_gen.samples}")

# ─────────────────────────────────────────────
# 2. DATASET STATS (for report Table 1)
# ─────────────────────────────────────────────

def count_images(split):
    p = DATA_DIR / split
    normal    = len(list((p / "NORMAL").glob("*.jpeg")))
    pneumonia = len(list((p / "PNEUMONIA").glob("*.jpeg")))
    return normal, pneumonia

for split in ["train", "val", "test"]:
    n, p = count_images(split)
    print(f"{split:6s}: NORMAL={n:4d}  PNEUMONIA={p:4d}  Total={n+p:4d}")

# ─────────────────────────────────────────────
# 3. SAMPLE IMAGE GRID (Required Figure)
# ─────────────────────────────────────────────

def plot_sample_grid(data_dir, n_each=4, save_path="figures/sample_grid.png"):
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(2, n_each, figsize=(3*n_each, 6))
    for row, label in enumerate(["NORMAL", "PNEUMONIA"]):
        imgs = list((data_dir / "train" / label).glob("*.jpeg"))[:n_each]
        for col, img_path in enumerate(imgs):
            img = plt.imread(str(img_path))
            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].set_title(label, fontsize=10,
                                      color='green' if label=='NORMAL' else 'red')
            axes[row, col].axis('off')
    plt.suptitle("Sample Chest X-Rays: NORMAL vs PNEUMONIA", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()
    print(f"Saved: {save_path}")

plot_sample_grid(DATA_DIR)

# ─────────────────────────────────────────────
# 4. CLASS WEIGHTS (handle imbalance)
# ─────────────────────────────────────────────

labels = train_gen.classes  # 0=NORMAL, 1=PNEUMONIA
class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}
print("Class weights:", class_weight_dict)

# ─────────────────────────────────────────────
# 5. MODEL — EfficientNetB0 Transfer Learning
# ─────────────────────────────────────────────

def build_model(trainable_backbone=False):
    base = applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = trainable_backbone

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs, outputs)
    return model, base

model, base = build_model(trainable_backbone=False)
model.summary()

# ─────────────────────────────────────────────
# 6. PHASE 1: Train head only (frozen backbone)
# ─────────────────────────────────────────────

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc')]
)

callbacks = [
    keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor='val_auc'),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, monitor='val_auc')
]

os.makedirs("figures", exist_ok=True)

history1 = model.fit(
    train_gen,
    epochs=EPOCHS_FT,
    validation_data=val_gen,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

# ─────────────────────────────────────────────
# 7. PHASE 2: Fine-tune top layers of backbone
# ─────────────────────────────────────────────

# Unfreeze top 30 layers of EfficientNetB0
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-4),  # lower LR for fine-tuning
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc')]
)

history2 = model.fit(
    train_gen,
    epochs=EPOCHS_UF,
    validation_data=val_gen,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

model.save("pneumonia_model.keras")

# ─────────────────────────────────────────────
# 8. TRAINING HISTORY PLOT
# ─────────────────────────────────────────────

def plot_history(h1, h2, save_path="figures/training_history.png"):
    # Concatenate both phases
    auc   = h1.history['auc']   + h2.history['auc']
    val_auc = h1.history['val_auc'] + h2.history['val_auc']
    loss  = h1.history['loss']  + h2.history['loss']
    val_loss = h1.history['val_loss'] + h2.history['val_loss']

    ep = range(1, len(auc)+1)
    phase_split = len(h1.history['auc'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(ep, auc, 'b-', label='Train AUC')
    ax1.plot(ep, val_auc, 'r--', label='Val AUC')
    ax1.axvline(phase_split, color='gray', ls=':', label='Fine-tune start')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('AUC')
    ax1.set_title('AUC over Training'); ax1.legend()

    ax2.plot(ep, loss, 'b-', label='Train Loss')
    ax2.plot(ep, val_loss, 'r--', label='Val Loss')
    ax2.axvline(phase_split, color='gray', ls=':', label='Fine-tune start')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
    ax2.set_title('Loss over Training'); ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")

plot_history(history1, history2)

# ─────────────────────────────────────────────
# 9. PREDICTIONS ON TEST SET
# ─────────────────────────────────────────────

test_gen.reset()
y_prob = model.predict(test_gen, verbose=1).ravel()
y_true = test_gen.classes  # 0=NORMAL, 1=PNEUMONIA

# ─────────────────────────────────────────────
# 10. ROC CURVE & THRESHOLD SELECTION
#     Target: sensitivity ≥ 90% (clinical motivation)
#     In screening, missing pneumonia (FN) is worse than a false alarm (FP)
# ─────────────────────────────────────────────

fpr, tpr, thresholds = roc_curve(y_true, y_prob)
auc_score = roc_auc_score(y_true, y_prob)

# Find threshold where recall (TPR) >= TARGET_RECALL
valid_idx = np.where(tpr >= TARGET_RECALL)[0]
# Among those, pick the one with highest specificity (lowest FPR)
best_idx = valid_idx[np.argmin(fpr[valid_idx])]
best_threshold = thresholds[best_idx]
achieved_sensitivity = tpr[best_idx]
achieved_specificity = 1 - fpr[best_idx]

print(f"\nROC-AUC: {auc_score:.4f}")
print(f"Selected threshold: {best_threshold:.4f}")
print(f"Sensitivity: {achieved_sensitivity:.4f}  |  Specificity: {achieved_specificity:.4f}")

# Plot ROC
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, 'b-', lw=2, label=f'EfficientNetB0 (AUC={auc_score:.3f})')
ax.plot([0,1],[0,1], 'k--', label='Random')
ax.scatter(fpr[best_idx], tpr[best_idx], color='red', zorder=5,
           label=f'Operating point\n(Sen={achieved_sensitivity:.2f}, Spec={achieved_specificity:.2f})\nThreshold={best_threshold:.3f}')
ax.set_xlabel('1 - Specificity (FPR)'); ax.set_ylabel('Sensitivity (TPR)')
ax.set_title('ROC Curve — Test Set')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig("figures/roc_curve.png", dpi=150, bbox_inches='tight')
plt.show()

# ─────────────────────────────────────────────
# 11. CONFUSION MATRIX AT CHOSEN THRESHOLD
# ─────────────────────────────────────────────

y_pred = (y_prob >= best_threshold).astype(int)
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(f"  TN={tn}  FP={fp}")
print(f"  FN={fn}  TP={tp}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['NORMAL','PNEUMONIA']))

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pred NORMAL','Pred PNEUMONIA'],
            yticklabels=['True NORMAL','True PNEUMONIA'], ax=ax)
ax.set_title(f'Confusion Matrix (threshold={best_threshold:.3f})')
plt.tight_layout()
plt.savefig("figures/confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.show()

# ─────────────────────────────────────────────
# 12. SUMMARY METRICS TABLE (for report)
# ─────────────────────────────────────────────

sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
ppv         = tp / (tp + fp)
npv         = tn / (tn + fn)
f1          = f1_score(y_true, y_pred)

print("\n========= FINAL METRICS =========")
print(f"  AUC-ROC:     {auc_score:.4f}")
print(f"  Sensitivity: {sensitivity:.4f}  (recall for PNEUMONIA)")
print(f"  Specificity: {specificity:.4f}  (recall for NORMAL)")
print(f"  PPV:         {ppv:.4f}  (precision for PNEUMONIA)")
print(f"  NPV:         {npv:.4f}  (precision for NORMAL)")
print(f"  F1-Score:    {f1:.4f}")
print(f"  Threshold:   {best_threshold:.4f}")
print("=================================")

print("\nAll figures saved to ./figures/")
