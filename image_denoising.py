"""
Encoder-Decoder Model for Image Denoising
==========================================
Features added from reference repo (Shaun07a/Denoising-Images):
  - Real paired image folder support  : clean_images/ + noisy_images/
  - Pillow-based image loader         : load_img / img_to_array at 128x128
  - sklearn train_test_split (80/20)
  - Deeper Encoder: 32 -> 64 filters
  - TF log suppression (TF_CPP_MIN_LOG_LEVEL=2)
  - Auto-generates paired folders from MNIST if they don't exist (fallback)
"""

import os, sys, io, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress verbose TF C++ logs
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, Input
from tensorflow.keras.models import Model

from sklearn.model_selection import train_test_split
from PIL import Image as PILImage

np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CLEAN_DIR   = os.path.join(BASE_DIR, "clean_images")
NOISY_DIR   = os.path.join(BASE_DIR, "noisy_images")
IMG_SIZE    = (128, 128)
NOISE_FACTOR = 0.5

# ═══════════════════════════════════════════════════════════════════════
# Step 0 | Auto-generate paired dataset from MNIST if folders missing
# ═══════════════════════════════════════════════════════════════════════
def generate_mnist_dataset(clean_dir, noisy_dir, n=200, noise_factor=0.5):
    """Export N MNIST images as 128x128 PNG pairs into clean/noisy folders."""
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(noisy_dir, exist_ok=True)

    print("  Downloading MNIST and generating paired image folders ...")
    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    x_train = x_train[:n].astype("float32") / 255.0

    for i, img_arr in enumerate(x_train):
        noisy_arr = np.clip(
            img_arr + noise_factor * np.random.normal(0, 1, img_arr.shape),
            0.0, 1.0
        )
        # Resize to 128x128
        clean_pil = PILImage.fromarray((img_arr * 255).astype(np.uint8)).resize(IMG_SIZE, PILImage.LANCZOS)
        noisy_pil = PILImage.fromarray((noisy_arr * 255).astype(np.uint8)).resize(IMG_SIZE, PILImage.LANCZOS)

        clean_pil.save(os.path.join(clean_dir, f"clean_{i:04d}.png"))
        noisy_pil.save(os.path.join(noisy_dir, f"noisy_{i:04d}.png"))

    print(f"  Saved {n} clean + {n} noisy images (128x128) to folders.")

# ═══════════════════════════════════════════════════════════════════════
# Step 1 | Load Dataset
# ═══════════════════════════════════════════════════════════════════════
print("=" * 60)
print(" Step 1 | Checking / Loading Dataset ...")
print("=" * 60)

clean_files = []
if os.path.isdir(CLEAN_DIR):
    clean_files = sorted([
        f for f in os.listdir(CLEAN_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ])

if len(clean_files) == 0:
    print("  No real images found. Auto-generating paired dataset from MNIST ...")
    generate_mnist_dataset(CLEAN_DIR, NOISY_DIR, n=200, noise_factor=NOISE_FACTOR)
    clean_files = sorted([
        f for f in os.listdir(CLEAN_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ])
    print(f"  Dataset Mode : MNIST-generated (auto-fallback)")
else:
    print(f"  Dataset Mode : Real paired images found")

print(f"  Images found : {len(clean_files)}")

# Load clean and noisy image arrays
clean_images = []
noisy_images = []

for fname in clean_files:
    # Load clean image
    clean_img = load_img(
        os.path.join(CLEAN_DIR, fname),
        color_mode="grayscale",
        target_size=IMG_SIZE
    )
    clean_images.append(img_to_array(clean_img))

    # Load matching noisy image (same name but with "noisy" prefix)
    noisy_fname = fname.replace("clean_", "noisy_")
    noisy_path  = os.path.join(NOISY_DIR, noisy_fname)
    if os.path.exists(noisy_path):
        noisy_img = load_img(noisy_path, color_mode="grayscale", target_size=IMG_SIZE)
        noisy_images.append(img_to_array(noisy_img))
    else:
        # Fallback: add noise programmatically
        img_arr   = img_to_array(clean_img) / 255.0
        noisy_arr = np.clip(img_arr + NOISE_FACTOR * np.random.normal(0, 1, img_arr.shape), 0, 1)
        noisy_images.append(noisy_arr * 255.0)

clean_images = np.array(clean_images) / 255.0
noisy_images = np.array(noisy_images) / 255.0

print(f"  Image shape  : {clean_images.shape}")

# ═══════════════════════════════════════════════════════════════════════
# Step 2 | Train / Test Split  (sklearn - 80/20)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(" Step 2 | Train/Test Split (sklearn, 80/20) ...")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    noisy_images,
    clean_images,
    test_size=0.2,
    random_state=42
)

print(f"  Training samples : {len(X_train)}")
print(f"  Test samples     : {len(X_test)}")

# ═══════════════════════════════════════════════════════════════════════
# Step 3 | Build Deeper Encoder-Decoder (32 -> 64 filters)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(" Step 3 | Building Deeper Encoder-Decoder architecture ...")
print("=" * 60)

input_img = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1), name="input_image")

# -- Encoder -----------------------------------------------------------
x = Conv2D(32, (3, 3), activation="relu", padding="same", name="enc_conv1")(input_img)
x = MaxPooling2D((2, 2), padding="same", name="enc_pool1")(x)     # 64x64

x = Conv2D(64, (3, 3), activation="relu", padding="same", name="enc_conv2")(x)
encoded = MaxPooling2D((2, 2), padding="same", name="enc_pool2")(x) # 32x32

# -- Decoder -----------------------------------------------------------
x = Conv2D(64, (3, 3), activation="relu", padding="same", name="dec_conv1")(encoded)
x = UpSampling2D((2, 2), name="dec_up1")(x)                        # 64x64

x = Conv2D(32, (3, 3), activation="relu", padding="same", name="dec_conv2")(x)
x = UpSampling2D((2, 2), name="dec_up2")(x)                        # 128x128

decoded = Conv2D(1, (3, 3), activation="sigmoid", padding="same", name="output_image")(x)

model = Model(input_img, decoded, name="encoder_decoder_denoiser")
model.summary()

# ═══════════════════════════════════════════════════════════════════════
# Step 4 | Compile with MSE Loss
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(" Step 4 | Compiling model with MSE loss ...")
print("=" * 60)

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
print("  Optimizer : Adam")
print("  Loss      : Mean Squared Error (MSE)")

# ═══════════════════════════════════════════════════════════════════════
# Step 5 | Train the Model
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(" Step 5 | Training ... (10 epochs, batch 8)")
print("=" * 60)

t0 = time.time()
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=8,
    validation_data=(X_test, y_test),
    verbose=1
)
elapsed = time.time() - t0
print(f"\n  Training complete in {elapsed:.1f}s")

# ═══════════════════════════════════════════════════════════════════════
# Step 6 | Evaluate
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(" Step 6 | Evaluating on test set ...")
print("=" * 60)

test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"  Test MSE : {test_loss:.5f}")
print(f"  Test MAE : {test_mae:.5f}")

# ═══════════════════════════════════════════════════════════════════════
# Step 7 | Predict and Display Results
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(" Step 7 | Generating comparison plots ...")
print("=" * 60)

decoded_images = model.predict(X_test, verbose=0)

n = 5   # number of samples to show
fig, axes = plt.subplots(3, n, figsize=(16, 7))
fig.suptitle(
    "Encoder-Decoder Image Denoising\n"
    f"Test MSE: {test_loss:.5f}  |  Test MAE: {test_mae:.5f}",
    fontsize=13, fontweight="bold"
)

titles = ["Noisy Input", "Original (Clean)", "Reconstructed"]
rows   = [X_test, y_test, decoded_images]

for row_idx, (title, row_data) in enumerate(zip(titles, rows)):
    for col_idx in range(n):
        ax = axes[row_idx, col_idx]
        ax.imshow(row_data[col_idx].reshape(IMG_SIZE), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        if col_idx == 0:
            ax.set_ylabel(title, fontsize=10, fontweight="bold",
                          rotation=90, labelpad=50, va="center")

plt.tight_layout()
result_path = os.path.join(BASE_DIR, "denoising_results.png")
plt.savefig(result_path, dpi=150, bbox_inches="tight")
print(f"  Comparison image saved -> {result_path}")

# Training curves
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
fig2.suptitle("Training History", fontsize=13, fontweight="bold")

axes2[0].plot(history.history["loss"],     label="Train MSE")
axes2[0].plot(history.history["val_loss"], label="Val  MSE")
axes2[0].set_title("MSE Loss"); axes2[0].set_xlabel("Epoch"); axes2[0].legend()

axes2[1].plot(history.history["mae"],     label="Train MAE")
axes2[1].plot(history.history["val_mae"], label="Val  MAE")
axes2[1].set_title("MAE"); axes2[1].set_xlabel("Epoch"); axes2[1].legend()

plt.tight_layout()
curve_path = os.path.join(BASE_DIR, "training_curves.png")
plt.savefig(curve_path, dpi=150, bbox_inches="tight")
print(f"  Training curves saved -> {curve_path}")

print("\n" + "=" * 60)
print("  All done!")
print("=" * 60)
