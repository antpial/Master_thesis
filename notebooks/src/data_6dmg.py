"""Loader for the 6DMG air-writing database (MotionChar.db, SQLite)."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# Per-sample columns of the `data` blob (row-major, float32, 14 values per sample).
# Order inferred from the data and the 6DMG Motion_Tracking page (quaternion is w-x-y-z,
# position/orientation in world frame, acc/gyro in device frame). Units are checked in 01_EDA.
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
        records.append({
            "name": name,
            "label": label,
            "category": category,
            "tester": tester,
            "trial": trial,
            "length": length,
            "righthand": righthand,
            "data": np.frombuffer(data, dtype="<f4").reshape(length, len(COLUMNS)),
            "noise": np.frombuffer(noise, dtype="<f4"),
            "bias": np.frombuffer(bias, dtype="<f4"),
        })
    return pd.DataFrame(records)


# Tests: run with `pytest notebooks/src/data_6dmg.py`.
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
