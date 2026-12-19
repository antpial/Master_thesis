"""Reference DSP in Python. The firmware C code must give the same output (checked in HIL).

Input: acc [g] and gyro [rad/s] in the device frame, sampled uniformly at `fs`.
Output: model input of shape (n, 6) = 3 acc + 3 gyro channels.
"""
import numpy as np

FRAMES = ["none", "gravity", "pca", "gravity_pca"]


def remove_gravity(acc, gyro, fs, tau, g0):
    """Complementary filter that tracks gravity in the device frame.

    Every sample: turn the previous gravity estimate with the gyro (fast, but drifts),
    then pull it slightly towards the accelerometer (noisy, but does not drift).
    tau [s] sets how slowly it trusts the accelerometer. Returns (linear acc, gravity estimate).
    """
    dt = 1 / fs
    alpha = tau / (tau + dt)
    g = np.array(g0, dtype=float)
    lin = np.zeros_like(acc)
    grav = np.zeros_like(acc)
    for k in range(len(acc)):
        wx, wy, wz = gyro[k]
        # Seen from the rotating device, gravity turns the other way: dg/dt = -w x g.
        g = g - dt * np.array([wy * g[2] - wz * g[1], wz * g[0] - wx * g[2], wx * g[1] - wy * g[0]])
        g = alpha * g + (1 - alpha) * acc[k]
        grav[k] = g
        lin[k] = acc[k] - g
    return lin, grav


def resample_to_n(x, n):
    """Linear interpolation of a uniformly sampled (L, c) signal to n samples (first and last sample kept)."""
    pos = np.linspace(0, len(x) - 1, n)
    return np.stack([np.interp(pos, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])], axis=1)


def rotation_to_up(grav):
    """(n, 3) gravity vectors -> (n, 3, 3) rotations that turn gravity to +z (removes the tilt).

    New axes: z = up (gravity), x = the device x axis laid flat (its part perpendicular to gravity), y = z cross x.
    The device x axis fixes the heading, because gravity alone cannot. Not defined when gravity points
    along the device x axis (device rolled 90 degrees); in 6DMG this almost never happens (see 02_preprocessing).
    """
    u = grav / np.linalg.norm(grav, axis=1, keepdims=True)
    x = np.array([1.0, 0.0, 0.0]) - u[:, :1] * u
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.stack([x, np.cross(u, x), u], axis=1)


def pca_rotation(lin):
    """3x3 rotation whose rows are the main motion directions of (n, 3) linear acc, largest first.

    The sign of each direction is not defined by PCA; we choose it so that the projection is skewed
    to the positive side. The third axis is the cross product, so the result is a proper rotation.
    """
    x = lin - lin.mean(axis=0)
    _, vecs = np.linalg.eigh(x.T @ x)
    e1, e2 = vecs[:, 2], vecs[:, 1]
    if np.sum((x @ e1) ** 3) < 0:
        e1 = -e1
    if np.sum((x @ e2) ** 3) < 0:
        e2 = -e2
    return np.stack([e1, e2, np.cross(e1, e2)])


def pca_rotation_horizontal(lin):
    """3x3 rotation about the vertical axis (z) that turns the main horizontal motion direction of
    gravity-aligned (n, 3) linear acc to x. z stays up. Sign chosen as in `pca_rotation`.
    """
    x = lin[:, :2] - lin[:, :2].mean(axis=0)
    _, vecs = np.linalg.eigh(x.T @ x)
    c, s = vecs[:, 1]
    if np.sum((x @ vecs[:, 1]) ** 3) < 0:
        c, s = -c, -s
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def preprocess(acc, gyro, g0, fs, tau, n, frame):
    """Full pipeline for one gesture -> (n, 6) model input in the chosen frame.

    Gravity is always removed. Then:
    none:        device frame (baseline without coordinate normalization).
    gravity:     every sample turned so that gravity points to +z (tilt removed).
    pca:         turned to the main motion directions of this gesture (3D PCA).
    gravity_pca: gravity alignment, then turned about the vertical axis to the main horizontal motion direction.
    """
    lin, grav = remove_gravity(acc, gyro, fs, tau, g0)
    x = resample_to_n(np.hstack([lin, gyro, grav]), n)
    lin, gyro, grav = x[:, :3], x[:, 3:6], x[:, 6:]
    if frame in ("gravity", "gravity_pca"):
        r = rotation_to_up(grav)
        lin = np.einsum("nij,nj->ni", r, lin)
        gyro = np.einsum("nij,nj->ni", r, gyro)
    if frame == "pca":
        r = pca_rotation(lin)
        lin = lin @ r.T
        gyro = gyro @ r.T
    if frame == "gravity_pca":
        r = pca_rotation_horizontal(lin)
        lin = lin @ r.T
        gyro = gyro @ r.T
    return np.hstack([lin, gyro])


def fit_normalization(x):
    """Per-channel mean and std of (gestures, n, channels). Fit on training data only."""
    return x.mean(axis=(0, 1)), x.std(axis=(0, 1))
