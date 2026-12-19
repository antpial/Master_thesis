from pathlib import Path

import numpy as np

from src.data_6dmg import COLUMNS, adapt, axis_rotation, load_gestures, make_folds, true_gravity

DB_PATH = Path(__file__).parent.parent.parent / "MotionChar.db"


def test_load_gestures():
    df = load_gestures(DB_PATH)
    assert len(df) == 8571
    assert df["label"].nunique() == 62
    assert set(df["category"]) == {"lower", "upper", "num"}

    row = df.iloc[0]
    assert row["data"].shape == (row["length"], len(COLUMNS))
    assert row["noise"].shape == (3,)
    assert row["bias"].shape == (3,)


def test_signal_units():
    df = load_gestures(DB_PATH)
    d = np.concatenate(df["data"].tolist())
    # Timestamps in ms at ~60 Hz.
    dt = np.diff(df.iloc[0]["data"][:, 0])
    assert abs(np.median(dt) - 1000 / 60) < 0.5
    # Unit quaternions.
    assert np.allclose(np.linalg.norm(d[:, 4:8], axis=1), 1.0, atol=1e-2)
    # Accelerations in g, gravity included -> mean magnitude close to 1.
    assert abs(np.linalg.norm(d[:, 8:11], axis=1).mean() - 1.0) < 0.2


def test_gyro_axis_order():
    # Gravity seen from the device turns as dg/dt = -gyro x g. With the reordered gyro this must
    # fit much better than the change of g itself.
    df = load_gestures(DB_PATH)
    err, size = [], []
    for d in df["data"].iloc[::50]:
        g = true_gravity(d)
        dg = np.diff(g, axis=0) / np.diff(d[:, 0] / 1000)[:, None]
        err.append(np.linalg.norm(dg + np.cross(d[1:, 11:14], g[1:]), axis=1).mean())
        size.append(np.linalg.norm(dg, axis=1).mean())
    assert np.median(err) < 0.6 * np.median(size)


def test_adapt():
    d = load_gestures(DB_PATH)["data"].iloc[0]
    acc, gyro, g0 = adapt(d, fs=60)
    assert acc.shape == gyro.shape
    assert abs(len(acc) - len(d)) <= 2
    assert abs(np.linalg.norm(g0) - 1) < 1e-3


def test_make_folds():
    folds = make_folds([f"T{i}" for i in range(25)], k=5, seed=0)
    assert len(folds) == 5
    assert sorted(sum(folds, [])) == sorted(f"T{i}" for i in range(25))


def test_axis_rotation():
    r = axis_rotation(2, 90)
    assert np.allclose(r @ [1, 0, 0], [0, 1, 0])
    assert np.isclose(np.linalg.det(axis_rotation(0, 33)), 1)
