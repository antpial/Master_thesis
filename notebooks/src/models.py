"""The three model architectures compared in experiment 1, their cost (parameters, MACs) and conversion to TFLite."""
import tempfile

import keras
import numpy as np
import tensorflow as tf
from keras import layers

# model.export logs every written file at INFO level.
tf.get_logger().setLevel("ERROR")


def make_mlp(n, channels, classes):
    return keras.Sequential([
        keras.Input((n, channels)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(classes, activation="softmax"),
    ], name="mlp")


def make_cnn(n, channels, classes):
    return keras.Sequential([
        keras.Input((n, channels)),
        layers.Conv1D(32, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(classes, activation="softmax"),
    ], name="cnn")


def make_gru(n, channels, classes):
    # unroll=True: the 64 time steps become plain ops (matmul, add, sigmoid, tanh) that TFLM supports,
    # instead of a loop op that it does not.
    return keras.Sequential([
        keras.Input((n, channels)),
        layers.GRU(64, unroll=True),
        layers.Dense(classes, activation="softmax"),
    ], name="gru")


def count_macs(model):
    """Multiply-accumulate operations for one gesture (only the matrix products; activations and pooling are ignored)."""
    macs = 0
    for layer in model.layers:
        _, *shape_in = layer.input.shape
        _, *shape_out = layer.output.shape
        if isinstance(layer, layers.Dense):
            macs += shape_in[-1] * shape_out[-1]
        elif isinstance(layer, layers.Conv1D):
            steps, c_out = shape_out
            macs += steps * layer.kernel_size[0] * shape_in[-1] * c_out
        elif isinstance(layer, layers.GRU):
            steps, c_in = shape_in
            h = layer.units
            # 3 gates, each: input (c_in) and previous state (h) times h weights, every time step.
            macs += steps * 3 * (c_in * h + h * h)
    return macs


def to_tflite(model, x_rep=None):
    """Keras model -> .tflite bytes for one gesture at a time (batch size 1).

    Without x_rep: FP32. With x_rep (a few hundred normalized training gestures): full INT8
    post-training quantization; x_rep is used to find the value range of every tensor.
    A fixed batch size of 1 avoids extra shape ops that a variable batch size would add.
    """
    path = tempfile.mkdtemp()
    model.export(path, input_signature=[tf.TensorSpec([1, *model.input_shape[1:]], tf.float32)], verbose=False)
    converter = tf.lite.TFLiteConverter.from_saved_model(path)
    if x_rep is not None:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: ([x[None].astype("float32")] for x in x_rep)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    return converter.convert()


def run_tflite(model_bytes, x):
    """Run every gesture of x through a .tflite model with the TFLite interpreter; returns the scores (float).

    For an INT8 model the input is quantized, q = round(x / s) + z, and the output converted back, (q - z) * s.
    """
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    scores = []
    for xi in x:
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            xi = np.clip(np.round(xi / s) + z, -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], xi[None])
        interpreter.invoke()
        o = interpreter.get_tensor(out["index"])[0]
        if out["dtype"] == np.int8:
            s, z = out["quantization"]
            o = (o.astype(np.float32) - z) * s
        scores.append(o)
    return np.array(scores)
