import keras
import numpy as np
import tensorflow as tf
from keras import layers

from src.models import count_macs, make_cnn, make_gru, make_mlp, run_tflite, to_tflite


def test_count_macs_by_hand():
    dense = keras.Sequential([keras.Input((10, 3)), layers.Flatten(), layers.Dense(5)])
    assert count_macs(dense) == 30 * 5
    conv = keras.Sequential([keras.Input((10, 3)), layers.Conv1D(4, 3, padding="same")])
    assert count_macs(conv) == 10 * 3 * 3 * 4
    gru = keras.Sequential([keras.Input((10, 3)), layers.GRU(8)])
    assert count_macs(gru) == 10 * 3 * (3 * 8 + 8 * 8)


def test_models_output_shape():
    for make in [make_mlp, make_cnn, make_gru]:
        model = make(64, 6, 26)
        assert model.output_shape == (None, 26)


def test_to_tflite_int8():
    model = make_cnn(64, 6, 26)
    x = np.random.default_rng(0).normal(size=(20, 64, 6))
    interpreter = tf.lite.Interpreter(model_content=to_tflite(model, x))
    assert interpreter.get_input_details()[0]["dtype"] == np.int8
    assert list(interpreter.get_input_details()[0]["shape"]) == [1, 64, 6]


def test_run_tflite_matches_keras():
    model = make_mlp(64, 6, 26)
    x = np.random.default_rng(0).normal(size=(5, 64, 6)).astype("float32")
    scores = run_tflite(to_tflite(model), x)
    assert np.allclose(scores, model.predict(x, verbose=0), atol=1e-5)
