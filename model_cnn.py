# src/model_cnn.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_cnn(input_shape, num_classes=3, dropout=0.2, filters=(64,128), kernels=(5,3)):
    """
    1D-CNN para capturar patrones locales (temporal).
    """
    inputs = keras.Input(shape=input_shape)  # (T, F)
    x = inputs
    for f, k in zip(filters, kernels):
        x = layers.Conv1D(filters=f, kernel_size=k, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="cnn_1d")
    return model
