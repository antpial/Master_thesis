import numpy as np

from src.data_6dmg import axis_rotation, rotate_grip
from src.dsp import FRAMES, pca_rotation, pca_rotation_horizontal, preprocess, remove_gravity, resample_to_n, rotation_to_up


def test_remove_gravity_still():
    # Device lying still and tilted: everything is gravity, linear acc must be 0.
    g = np.array([0.0, 0.6, 0.8])
    acc = np.tile(g, (100, 1))
    lin, grav = remove_gravity(acc, np.zeros_like(acc), fs=60, tau=2.0, g0=g)
    assert np.allclose(lin, 0, atol=1e-9)
    assert np.allclose(grav, g)


def test_remove_gravity_pure_rotation():
    # Device turning about x at 2 rad/s without moving: acc is gravity turning in the device frame,
    # so linear acc must stay close to 0 even with a slow accelerometer correction.
    fs, w = 200, 2.0
    t = np.arange(0, 2, 1 / fs)
    acc = np.stack([np.zeros_like(t), np.cos(w * t), np.sin(w * t)], axis=1)
    gyro = np.tile([-w, 0.0, 0.0], (len(t), 1))
    lin, _ = remove_gravity(acc, gyro, fs=fs, tau=2.0, g0=acc[0])
    assert np.abs(lin).max() < 0.05


def test_resample_to_n():
    x = np.arange(10.0)[:, None]
    y = resample_to_n(x, 4)
    assert np.allclose(y[:, 0], [0, 3, 6, 9])


def test_rotation_to_up():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(20, 3))
    r = rotation_to_up(g)
    up = np.einsum("nij,nj->ni", r, g / np.linalg.norm(g, axis=1, keepdims=True))
    assert np.allclose(up, [0, 0, 1])
    assert np.allclose(np.linalg.det(r), 1)
    # Gravity along -z (device pointing up) must work too.
    assert np.allclose(rotation_to_up(np.array([[0.0, 0.0, -1.0]]))[0] @ [0, 0, -1], [0, 0, 1])


def test_pca_rotation():
    rng = np.random.default_rng(0)
    lin = rng.normal(size=(64, 3)) * [3.0, 1.0, 0.1]
    r = pca_rotation(lin)
    assert np.allclose(r @ r.T, np.eye(3))
    assert np.isclose(np.linalg.det(r), 1)
    assert abs(r[0, 0]) > 0.99  # largest motion is along x


def test_preprocess_shapes():
    rng = np.random.default_rng(0)
    acc = rng.normal(size=(100, 3)) * 0.1 + [0, 1, 0]
    gyro = rng.normal(size=(100, 3))
    for frame in FRAMES:
        assert preprocess(acc, gyro, [0, 1, 0], fs=60, tau=2.0, n=64, frame=frame).shape == (64, 6)


def test_pca_rotation_horizontal():
    rng = np.random.default_rng(0)
    lin = rng.normal(size=(64, 3)) * [0.2, 2.0, 1.0]  # main horizontal motion along y
    r = pca_rotation_horizontal(lin)
    assert np.isclose(np.linalg.det(r), 1)
    assert np.allclose(r[2], [0, 0, 1])  # vertical axis unchanged
    assert abs(r[0, 1]) > 0.99


def test_frames_invariant_to_grip():
    # Turning the sensor in the hand must not change the pca output (any turn),
    # nor the gravity output (turn about the device x axis, which fixes the heading).
    rng = np.random.default_rng(1)
    t = np.arange(100) / 60
    acc = np.stack([np.sin(3 * t), 0.5 * np.cos(2 * t), 0.2 * np.sin(5 * t)], axis=1) + [0.0, 0.8, 0.6]
    gyro = rng.normal(size=(100, 3)) * 0.5
    g0 = np.array([0.0, 0.8, 0.6])
    for frame, r in [("pca", axis_rotation(1, 50)), ("gravity", axis_rotation(0, 50))]:
        a = preprocess(acc, gyro, g0, 60, 2.0, 64, frame)
        b = preprocess(*rotate_grip(acc, gyro, g0, r), 60, 2.0, 64, frame)
        assert np.allclose(a, b, atol=1e-6), frame


def test_gravity_pca_invariant_without_tilt_change():
    # gravity_pca removes any grip turn exactly only if the tilt does not change during the gesture
    # (then two grips differ by a constant heading). No rotation + very slow filter = constant tilt.
    t = np.arange(100) / 60
    acc = np.stack([np.sin(3 * t), 0.5 * np.cos(2 * t), 0.2 * np.sin(5 * t)], axis=1) + [0.0, 0.8, 0.6]
    gyro = np.zeros_like(acc)
    g0 = np.array([0.0, 0.8, 0.6])
    r = axis_rotation(2, 50) @ axis_rotation(1, 30)
    a = preprocess(acc, gyro, g0, 60, 1e9, 64, "gravity_pca")
    b = preprocess(*rotate_grip(acc, gyro, g0, r), 60, 1e9, 64, "gravity_pca")
    assert np.allclose(a, b, atol=1e-6)
