# src/model_lstm.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_lstm(input_shape, num_classes=3, dropout=0.2, lstm_units=(128,64)):
    """
    LSTM para dependencias largas.
    """
    inputs = keras.Input(shape=input_shape)  # (T, F)
    x = inputs
    # Primera capa LSTM devuelve secuencia para apilar
    x = layers.LSTM(lstm_units[0], return_sequences=True, dropout=dropout, recurrent_dropout=0.0)(x)
    x = layers.LSTM(lstm_units[1], return_sequences=False, dropout=dropout, recurrent_dropout=0.0)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="lstm_seq")
    return model
