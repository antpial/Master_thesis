"""Loader and adapter for the 6DMG air-writing database (MotionChar.db, SQLite)."""
import sqlite3

import numpy as np
import pandas as pd

# Per-sample columns of `data` after loading (14 values per sample).
# Quaternion is w-x-y-z and rotates device frame -> world frame (world up = +y).
# Position/orientation in world frame, acc/gyro in device frame. Units are checked in 01_EDA.
COLUMNS = ["t",
           "px", "py", "pz",
           "qw", "qx", "qy", "qz",
           "ax", "ay", "az",
           "gx", "gy", "gz"]
ACC = ["ax", "ay", "az"]
GYRO = ["gx", "gy", "gz"]
POS = ["px", "py", "pz"]
QUAT = ["qw", "qx", "qy", "qz"]


def load_gestures(db_path):
    """Return one row per gesture. `data` is a (length, 14) array with columns COLUMNS."""
    con = sqlite3.connect(db_path)
    rows = con.execute("SELECT name, tester, trial, length, righthand, data, noise, bias "
                       "FROM GestureTable ORDER BY name, tester, trial").fetchall()
    con.close()

    records = []
    for name, tester, trial, length, righthand, data, noise, bias in rows:
        category, label = name.split("_")  # e.g. "upper_A" -> ("upper", "A")
        d = np.frombuffer(data, dtype="<f4").reshape(length, len(COLUMNS)).copy()
        # 6DMG stores angular speed as yaw, pitch, roll = rotation about device y, x, z (see 01_EDA).
        d[:, 11:14] = d[:, [12, 11, 13]]
        records.append({
            "name": name,
            "label": label,
            "category": category,
            "tester": tester,
            "trial": trial,
            "length": length,
            "righthand": righthand,
            "data": d,
            "noise": np.frombuffer(noise, dtype="<f4"),
            "bias": np.frombuffer(bias, dtype="<f4"),
        })
    return pd.DataFrame(records)


def quat_to_rotmat(q):
    """(n, 4) w-x-y-z quaternions -> (n, 3, 3) device-to-world rotation matrices."""
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def true_gravity(d):
    """Gravity direction (unit vector, pointing up) in the device frame for every sample, from the quaternion."""
    return np.einsum("nji,j->ni", quat_to_rotmat(d[:, 4:8]), np.array([0.0, 1.0, 0.0]))


def adapt(d, fs):
    """6DMG gesture -> what the device would see: acc [g] and gyro [rad/s] on a uniform time grid at `fs`.

    Also returns g0, the gravity direction at the start of the gesture. On the device the gravity filter
    runs all the time and has settled before the gesture starts; for 6DMG we take g0 from the quaternion.
    """
    t = (d[:, 0] - d[0, 0]) / 1000
    t_uniform = np.arange(0, t[-1], 1 / fs)
    acc = np.stack([np.interp(t_uniform, t, d[:, 8 + i]) for i in range(3)], axis=1)
    gyro = np.stack([np.interp(t_uniform, t, d[:, 11 + i]) for i in range(3)], axis=1)
    return acc, gyro, true_gravity(d[:1])[0]


def make_folds(testers, k, seed):
    """Split testers into k groups (one group = test set of one fold)."""
    rng = np.random.default_rng(seed)
    return [sorted(str(t) for t in fold) for fold in np.array_split(rng.permutation(sorted(testers)), k)]


def axis_rotation(axis, degrees):
    """3x3 rotation about device axis 0 (x), 1 (y) or 2 (z)."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def rotate_grip(acc, gyro, g0, r):
    """Simulate holding the controller differently: the sensor axes are turned by r relative to the hand.

    A fixed turn of the sensor turns every acc and gyro vector (and the starting gravity) the same way.
    """
    return acc @ r.T, gyro @ r.T, r @ g0
