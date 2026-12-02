"""Step 6: transfer learning with EfficientNetB0 (pretrained on ImageNet), then save the model."""
from pathlib import Path

import keras
import matplotlib.pyplot as plt
from keras import layers
from keras.applications import EfficientNetB0

from project_tools import load_data, prepare_data_efficientnet

IMAGE_SIZE = 128  # the 32 x 32 pictures are enlarged to 128 x 128 inside the model
EPOCHS_ROUND_1 = 10  # time test first; then 10
EPOCHS_ROUND_2 = 30  # time test first; then 30 (a maximum, EarlyStopping stops earlier)
BATCH_SIZE = 64  # smaller than for VGG16, because bigger pictures need more memory

FOLDER = Path(__file__).parent
MODELS = FOLDER / "models"
FIGURES = FOLDER / "figures"
MODELS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def build_efficientnet_model():
    """EfficientNetB0 without its own classifier (frozen), plus my new classifier for 10 classes."""
    base = EfficientNetB0(include_top=False, weights="imagenet",
                          input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    base.trainable = False
    inputs = keras.Input(shape=(32, 32, 3))
    # data augmentation (only active during training)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    # enlarge the pictures inside the model
    x = layers.Resizing(IMAGE_SIZE, IMAGE_SIZE)(x)
    # the pretrained part; training=False keeps its batch normalization as learned on ImageNet
    x = base(x, training=False)
    # my new classifier (the same as for VGG16)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    return model, base


def plot_history(history_1, history_2):
    """Save and show loss and accuracy of both rounds; the dotted line = start of round 2."""
    round_2_starts = len(history_1.history["loss"]) - 0.5
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
    for ax, name, title in [(ax_loss, "loss", "Loss"), (ax_acc, "accuracy", "Accuracy")]:
        ax.plot(history_1.history[name] + history_2.history[name], label="training")
        ax.plot(history_1.history["val_" + name] + history_2.history["val_" + name],
                label="validation")
        ax.axvline(round_2_starts, color="grey", linestyle=":")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "efficientnet_training_curves.png")
    plt.show()


keras.utils.set_random_seed(42)

x_train, y_train, x_test, y_test = load_data()
x_train, y_train = prepare_data_efficientnet(x_train, y_train)

model, base = build_efficientnet_model()

# Round 1: EfficientNetB0 stays frozen, only my new classifier learns
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])
model.summary()
history_1 = model.fit(
    x_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS_ROUND_1,
    validation_split=0.1,
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                             restore_best_weights=True)],
)

# Round 2 (fine-tuning): unfreeze EfficientNetB0 and continue with a very small learning rate
base.trainable = True
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])
model.summary()
history_2 = model.fit(
    x_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS_ROUND_2,
    validation_split=0.1,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ],
)

# Save without the optimizer's notes, so the file stays small
model.compile(loss="categorical_crossentropy", metrics=["accuracy"])
model.save(MODELS / "efficientnet_cifar10.keras")
print("Model saved:", MODELS / "efficientnet_cifar10.keras")
plot_history(history_1, history_2)