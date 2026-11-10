"""LEARNING VERSION (read this before the full codebase). Not executed by the AI.

The same CNN as src/models/cnn.py in one short file, trained on made-up
images (gray "smoke" blob vs. plain sky). Run it in Colab to see the ideas
work before touching real data:  python docs/role2/minimal_cnn_example.py
"""
import numpy as np
import keras
from keras import layers

keras.utils.set_random_seed(42)                     # like random_state=42 in scikit-learn

# 1. Fake data: 200 images 64x64x3, pixels 0-1; label 1 = smoke blob present
rng = np.random.default_rng(0)
x = rng.uniform(0.35, 0.55, (200, 64, 64, 3)).astype("float32")
y = np.array([0, 1] * 100, dtype="float32")
yy, xx = np.mgrid[0:64, 0:64]
blob = np.exp(-((xx - 32) ** 2 + (yy - 36) ** 2) / (2 * 6 ** 2))[..., None]
x[1::2] = x[1::2] * (1 - 0.6 * blob) + 0.8 * 0.6 * blob   # soft gray plume on positives

# 2. Feature extractor: [Conv -> BN -> ReLU] x2 -> MaxPool, filters growing 16 -> 128
inputs = keras.Input((64, 64, 3))
h = inputs
for filters in (16, 32, 64, 128):
    for _ in range(2):
        h = layers.Conv2D(filters, 3, padding="same")(h)   # learned 3x3 pattern detectors
        h = layers.BatchNormalization()(h)                 # course CNN-2 p.21: BN before ReLU
        h = layers.Activation("relu")(h)
    h = layers.MaxPooling2D(2)(h)                          # halve height and width
z = layers.GlobalAveragePooling2D()(h)                     # Z-code: 128 numbers per image

# 3. Classifier head: narrowing dense layers, one sigmoid output = P(smoke)
h = layers.Dense(64, activation="relu")(z)
outputs = layers.Dense(1, activation="sigmoid")(h)
model = keras.Model(inputs, outputs)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",                  # = log-loss; sigmoid output, not logits
              metrics=[keras.metrics.Recall(name="recall"), keras.metrics.AUC(curve="PR", name="pr_auc")])
model.summary()                                            # check the parameter count by hand

# 4. Train / validate. Here a simple random split is fine because the images are
#    independent; with FIgLib you MUST split by fire event (see data_access.py).
history = model.fit(x[:160], y[:160], validation_data=(x[160:], y[160:]),
                    epochs=5, batch_size=16, verbose=2)

# 5. Use it: probabilities, not labels. The threshold is a separate decision.
probs = model.predict(x[160:], verbose=0).ravel()
print("first 6 probabilities:", np.round(probs[:6], 2), "true labels:", y[160:166])

# 6. Z-codes for another model (what Role 5 reuses), course NN-4 p.12 / CNN-4 p.5
zcode_model = keras.Model(model.input, z)
print("Z-code shape:", zcode_model.predict(x[:2], verbose=0).shape)   # (2, 128)
