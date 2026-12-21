"""Conditional GAN for skin lesions: label 0 = benign, 1 = malignant.
Run in Google Colab with a GPU: Runtime > Change runtime type > T4 GPU."""
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

SIZE, NOISE, EPOCHS = 64, 100, 500

# 1. Data: PH2 (80 common nevi + 80 atypical nevi = benign, 40 melanomas = malignant)
import glob
import openpyxl

PH2_DIR = os.environ.get("PH2_DIR", "PH2Dataset")        # folder you unzipped
XLSX = os.environ.get("XLSX", "PH2_dataset.xlsx")

images, labels = [], []
for row in openpyxl.load_workbook(XLSX, data_only=True).active.iter_rows(values_only=True):
    name = str(row[0])
    if not name.startswith("IMD"):
        continue
    paths = glob.glob(os.path.join(PH2_DIR, "**", name + ".bmp"), recursive=True)
    if not paths:
        raise FileNotFoundError(f"{name}.bmp not found inside {PH2_DIR}")
    img = keras.utils.load_img(paths[0], target_size=(SIZE, SIZE))
    images.append(keras.utils.img_to_array(img) / 127.5 - 1.0)
    labels.append(1 if row[4] else 0)                    # column E = Melanoma

images, labels = np.array(images, "float32"), np.array(labels, "int32")
print("benign:", (labels == 0).sum(), " malignant:", (labels == 1).sum())

# Repeat melanomas so both classes appear about equally often
idx = np.concatenate([np.where(labels == 0)[0], np.tile(np.where(labels == 1)[0], 4)])

def augment(x, y):
    x = tf.image.random_flip_up_down(tf.image.random_flip_left_right(x))
    return tf.image.rot90(x, tf.random.uniform((), 0, 4, tf.int32)), y

ds = (tf.data.Dataset.from_tensor_slices((images[idx], labels[idx]))
        .shuffle(len(idx)).map(augment)
        .batch(32, drop_remainder=True).prefetch(tf.data.AUTOTUNE))

# 2. Generator: noise + label -> image
def build_generator():
    z = keras.Input((NOISE,))
    label = keras.Input((1,), dtype="int32")
    e = layers.Flatten()(layers.Embedding(2, 50)(label))
    x = layers.Concatenate()([z, e])
    x = layers.Dense(4 * 4 * 512, use_bias=False)(x)
    x = layers.Reshape((4, 4, 512))(x)
    x = layers.ReLU()(layers.BatchNormalization()(x))
    for f in (256, 128, 64):                             # 8, 16, 32
        x = layers.Conv2DTranspose(f, 4, 2, "same", use_bias=False)(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
    img = layers.Conv2DTranspose(3, 4, 2, "same", activation="tanh")(x)  # 64
    return keras.Model([z, label], img, name="generator")

# 3. Discriminator: image + label -> real or fake
def build_discriminator():
    img = keras.Input((SIZE, SIZE, 3))
    label = keras.Input((1,), dtype="int32")
    m = layers.Flatten()(layers.Embedding(2, SIZE * SIZE)(label))
    m = layers.Reshape((SIZE, SIZE, 1))(m)
    x = layers.Concatenate()([img, m])
    for f in (64, 128, 256, 512):
        x = layers.Conv2D(f, 4, 2, "same")(x)
        x = layers.LeakyReLU(0.2)(x)
        x = layers.Dropout(0.3)(x)
    out = layers.Dense(1)(layers.Flatten()(x))
    return keras.Model([img, label], out, name="discriminator")

G, D = build_generator(), build_discriminator()
bce = keras.losses.BinaryCrossentropy(from_logits=True)
g_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)
d_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)

# 4. One training step
@tf.function
def train_step(real, labels):
    labels = tf.reshape(labels, (-1, 1))
    z = tf.random.normal((tf.shape(real)[0], NOISE))
    with tf.GradientTape() as gt, tf.GradientTape() as dt:
        fake = G([z, labels], training=True)
        real_out = D([real, labels], training=True)
        fake_out = D([fake, labels], training=True)
        d_loss = (bce(0.9 * tf.ones_like(real_out), real_out)
                  + bce(tf.zeros_like(fake_out), fake_out))
        g_loss = bce(tf.ones_like(fake_out), fake_out)
    d_opt.apply_gradients(zip(dt.gradient(d_loss, D.trainable_variables), D.trainable_variables))
    g_opt.apply_gradients(zip(gt.gradient(g_loss, G.trainable_variables), G.trainable_variables))
    return d_loss, g_loss

# 5. Sample grid: top row benign, bottom row malignant
fixed_z = tf.random.normal((16, NOISE))
fixed_y = tf.constant([[0]] * 8 + [[1]] * 8)

def save_samples(epoch):
    imgs = (G([fixed_z, fixed_y], training=False).numpy() + 1) / 2
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i])
        ax.axis("off")
        ax.set_title("benign" if i < 8 else "malignant", fontsize=9)
    fig.savefig(f"samples_{epoch:03d}.png", bbox_inches="tight")
    plt.close(fig)

# 6. Train
history = []
for epoch in range(1, EPOCHS + 1):
    losses = np.mean([train_step(x, y) for x, y in ds], axis=0)
    history.append(losses)
    print(f"epoch {epoch}/{EPOCHS}  D loss {losses[0]:.3f}  G loss {losses[1]:.3f}")
    if epoch == 1 or epoch % 25 == 0 or epoch == EPOCHS:
        save_samples(epoch)
        G.save("cgan_generator.keras")

plt.plot(history)
plt.legend(["Discriminator", "Generator"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("loss.png")
