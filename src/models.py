"""A vizsgált neurális hálók (Keras)."""
from tensorflow import keras
from tensorflow.keras import layers


def build_mlp(dropout=0.0):
    """Egyszerű teljesen összekötött háló: a kép pixeleit egy vektorként kezeli."""
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Flatten(),
        layers.Dense(256, activation="relu", kernel_initializer="he_normal"),
        layers.Dropout(dropout),
        layers.Dense(128, activation="relu", kernel_initializer="he_normal"),
        layers.Dropout(dropout),
        layers.Dense(10, activation="softmax"),
    ], name="MLP")


def build_simple_cnn():
    """Kis CNN, regularizáció nélkül: 2 konvolúciós blokk + 1 rejtett réteg."""
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same", kernel_initializer="he_normal"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same", kernel_initializer="he_normal"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu", kernel_initializer="he_normal"),
        layers.Dense(10, activation="softmax"),
    ], name="EgyszeruCNN")


def build_improved_cnn():
    """Mélyebb CNN BatchNormalization-nel, dropouttal és data augmentationnel.

    Az augmentáció (vízszintes tükrözés, kis eltolás, kis zoom) csak tanításkor
    aktív, kiértékeléskor a Keras automatikusan kikapcsolja.
    """
    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomZoom(0.08),
    ], name="augmentacio")

    def block(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        return layers.Dropout(0.25)(x)

    inp = keras.Input((28, 28, 1))
    x = aug(inp)
    x = block(x, 32)
    x = block(x, 64)
    x = layers.Flatten()(x)
    x = layers.Dense(256, use_bias=False, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inp, out, name="JavitottCNN")
