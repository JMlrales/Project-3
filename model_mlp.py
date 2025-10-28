import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def residual_block(x, units, dropout=0.1):
    """
    Residual block con BatchNorm y LeakyReLU.
    """
    shortcut = x
    x = layers.Dense(units, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(dropout)(x)

    # Alinear dimensiones si son diferentes
    if shortcut.shape[-1] != units:
        shortcut = layers.Dense(units, kernel_initializer="he_normal")(shortcut)

    x = layers.Add()([shortcut, x])
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    return x


def build_mlp(input_shape, num_classes=3, dropout=0.1):
    """
    MLP avanzado con residuals, BatchNorm y LeakyReLU.
    Totalmente compatible con input_shape=(features,) o (timesteps, features).
    """
    inputs = keras.Input(shape=input_shape)
    x = layers.Flatten()(inputs)

    # Bloques residuales progresivos
    x = residual_block(x, 512, dropout)
    x = residual_block(x, 256, dropout)
    x = residual_block(x, 128, dropout)

    # Capa densa final
    x = layers.Dense(64, activation="selu")(x)
    x = layers.AlphaDropout(dropout)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="MLP_Residual_Finance")
    return model
