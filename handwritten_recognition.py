"""
Handwritten Character Recognition — CodeAlpha ML Internship (Task 3)
Author: Imran Ali Memon
Description: Recognize handwritten digits using CNN on the MNIST dataset.
             Uses TensorFlow/Keras for deep learning model.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

plt.style.use("seaborn-v0_8-whitegrid")
RANDOM_STATE = 42
FIGURE_DIR = "figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════
# 1. LOAD MNIST DATASET
# ═══════════════════════════════════════════════════════════
print("=" * 60)
print("HANDWRITTEN CHARACTER RECOGNITION (MNIST)")
print("=" * 60)

from sklearn.datasets import fetch_openml

print("\n📥 Loading MNIST dataset...")
mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
X, y = mnist.data, mnist.target.astype(int)

print(f"📊 Total samples: {X.shape[0]}")
print(f"📐 Image size: 28x28 = {X.shape[1]} features")
print(f"🏷️ Classes: {np.unique(y)} (digits 0-9)")

# ═══════════════════════════════════════════════════════════
# 2. EDA & VISUALIZATION
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 2a. Sample digits
fig, axes = plt.subplots(2, 10, figsize=(16, 4))
for digit in range(10):
    idx = np.where(y == digit)[0][:2]
    for row, i in enumerate(idx):
        axes[row, digit].imshow(X[i].reshape(28, 28), cmap="gray")
        axes[row, digit].axis("off")
        if row == 0:
            axes[row, digit].set_title(str(digit), fontsize=14, fontweight="bold")
plt.suptitle("Sample Handwritten Digits", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGURE_DIR}/01_sample_digits.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Saved: 01_sample_digits.png")

# 2b. Class Distribution
plt.figure(figsize=(10, 5))
unique, counts = np.unique(y, return_counts=True)
plt.bar(unique, counts, color=plt.cm.tab10(np.arange(10)), edgecolor="white")
plt.xlabel("Digit", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.title("Class Distribution in MNIST", fontsize=14, fontweight="bold")
plt.xticks(range(10))
for d, c in zip(unique, counts):
    plt.text(d, c + 100, str(c), ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{FIGURE_DIR}/02_class_distribution.png", dpi=150)
plt.close()
print("✅ Saved: 02_class_distribution.png")

# 2c. Average Digit Images
fig, axes = plt.subplots(1, 10, figsize=(16, 2))
for digit in range(10):
    avg = X[y == digit].mean(axis=0).reshape(28, 28)
    axes[digit].imshow(avg, cmap="hot")
    axes[digit].axis("off")
    axes[digit].set_title(str(digit), fontweight="bold")
plt.suptitle("Average Pixel Intensity per Digit", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGURE_DIR}/03_average_digits.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Saved: 03_average_digits.png")

# ═══════════════════════════════════════════════════════════
# 3. PREPROCESSING
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PREPROCESSING")
print("=" * 60)

# Normalize to [0, 1]
X_norm = X / 255.0

# Use a subset for faster training (full dataset is 70K)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
)
print(f"Training: {X_train.shape[0]} | Testing: {X_test.shape[0]}")

# Reshape for CNN: (samples, 28, 28, 1)
X_train_cnn = X_train.reshape(-1, 28, 28, 1)
X_test_cnn = X_test.reshape(-1, 28, 28, 1)

# One-hot encode labels
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(sparse_output=False)
y_train_ohe = ohe.fit_transform(y_train.reshape(-1, 1))
y_test_ohe = ohe.transform(y_test.reshape(-1, 1))

# ═══════════════════════════════════════════════════════════
# 4. BUILD & TRAIN CNN MODEL
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("CNN MODEL — TRAINING")
print("=" * 60)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    tf.random.set_seed(RANDOM_STATE)
    
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    model.summary()
    
    history = model.fit(
        X_train_cnn, y_train_ohe,
        epochs=10,
        batch_size=128,
        validation_split=0.1,
        verbose=1,
    )
    
    USE_CNN = True

except ImportError:
    print("⚠️  TensorFlow not installed. Falling back to sklearn classifiers.")
    USE_CNN = False

# Fallback: sklearn classifiers
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

if not USE_CNN:
    print("\n📌 Training Random Forest (sklearn fallback)...")
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"   Random Forest Accuracy: {acc:.4f}")

# ═══════════════════════════════════════════════════════════
# 5. EVALUATION & VISUALIZATION
# ═══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EVALUATION")
print("=" * 60)

if USE_CNN:
    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"], label="Train", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Validation", linewidth=2)
    axes[0].set_title("Model Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    
    axes[1].plot(history.history["loss"], label="Train", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Validation", linewidth=2)
    axes[1].set_title("Model Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURE_DIR}/04_training_curves.png", dpi=150)
    plt.close()
    print("✅ Saved: 04_training_curves.png")
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test_cnn, y_test_ohe, verbose=0)
    print(f"\n🏆 CNN Test Accuracy: {test_acc:.4f}")
    
    y_pred = model.predict(X_test_cnn).argmax(axis=1)
else:
    y_pred = rf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"\n🏆 Random Forest Test Accuracy: {test_acc:.4f}")

# Confusion Matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=range(10), yticklabels=range(10))
plt.title(f"Confusion Matrix (Accuracy: {test_acc:.4f})", fontsize=14, fontweight="bold")
plt.ylabel("Actual Digit")
plt.xlabel("Predicted Digit")
plt.tight_layout()
plt.savefig(f"{FIGURE_DIR}/05_confusion_matrix.png", dpi=150)
plt.close()
print("✅ Saved: 05_confusion_matrix.png")

# Classification Report
print(f"\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=[str(i) for i in range(10)]))

# Sample Predictions
fig, axes = plt.subplots(2, 8, figsize=(16, 4))
indices = np.random.choice(len(X_test), 16, replace=False)
for i, idx in enumerate(indices):
    ax = axes[i // 8, i % 8]
    ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
    actual = y_test.iloc[idx] if hasattr(y_test, "iloc") else y_test[idx]
    predicted = y_pred[idx]
    color = "green" if actual == predicted else "red"
    ax.set_title(f"P:{predicted}", fontsize=10, color=color, fontweight="bold")
    ax.axis("off")
plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIGURE_DIR}/06_sample_predictions.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Saved: 06_sample_predictions.png")

print(f"\n✅ Handwritten Character Recognition Complete!")
print(f"   Final Accuracy: {test_acc:.4f}")
