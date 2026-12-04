"""
Augmentations on RAW contract landmarks (numpy, [n, L, 3], zeros = missing).
They run before the in-graph featurizer, so the model learns from exactly the
kind of input the app sends. Each one simulates a real deployment difference:
  mirror            left-handed signer / selfie camera (proper mirror)
  affine            distance to camera, position in frame, phone tilt, aspect
  anthropometric    different arm length / face size between signers
  hand jitter       handshape variation, tracker noise
  speed             fast/slow signers
  camera fps        8-30 fps phones, irregular timestamps
  detection drops   MediaPipe losing a hand or the face for a few frames
"""
import numpy as np

from . import contract as C
from .extractor import resample

HANDS = (C.LHAND_START, C.RHAND_START)


def present(a):
    return np.abs(a).sum(-1) > 0


def _apply_xy(a, fn):
    """apply fn to xy of present landmarks only."""
    p = present(a)
    out = a.copy()
    xy = fn(a[..., :2].copy())
    out[..., :2] = np.where(p[..., None], xy, 0)
    out[..., 2] = np.where(p, out[..., 2], 0)
    return out


def _centre(a):
    p = present(a)
    if not p.any():
        return np.zeros(2, np.float32)
    return a[..., :2][p].mean(0)


def mirror(a):
    """Proper mirror: x -> K - x and person-left/right slots swapped."""
    c = _centre(a)
    out = _apply_xy(a, lambda xy: np.stack([2 * c[0] - xy[..., 0], xy[..., 1]], -1))
    return out[:, C.MIRROR_PERM]


def affine(a, rng, scale=(0.75, 1.3), rot=12, shift=0.25, stretch=0.08):
    c = _centre(a)
    s = rng.uniform(*scale)
    th = np.deg2rad(rng.uniform(-rot, rot))
    sx = 1 + rng.uniform(-stretch, stretch)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * s
    R = R @ np.diag([sx, 1.0])
    t = rng.uniform(-shift, shift, 2)
    out = _apply_xy(a, lambda xy: (xy - c) @ R.T + c + t)
    out[..., 2] *= s
    return out.astype(np.float32)


def anthropometric(a, rng, arm=(0.85, 1.15), face=(0.88, 1.12)):
    out = a.copy()
    p = present(a)
    for side, (sh, el, wr, hand) in enumerate([(1, 3, 5, C.LHAND_START), (2, 4, 6, C.RHAND_START)]):
        f = rng.uniform(*arm)
        S = a[:, sh, :2]
        okS = p[:, sh]
        for j in (el, wr):
            m = okS & p[:, j]
            out[m, j, :2] = S[m] + f * (a[m, j, :2] - S[m])
        # move the hand rigidly with its wrist
        hw = a[:, hand, :2]
        m = okS & p[:, hand]
        d = np.zeros_like(hw)
        d[m] = (S[m] + f * (hw[m] - S[m])) - hw[m]
        hp = p[:, hand:hand + 21]
        out[:, hand:hand + 21, :2] += np.where(hp[..., None], d[:, None, :], 0)
    g = rng.uniform(*face)
    sl = slice(C.FACE_START, C.FACE_START + C.N_FACE)
    nose = a[:, C.S_FNOSE, :2]
    fp = p[:, sl] & p[:, C.S_FNOSE][:, None]
    out[:, sl, :2] = np.where(fp[..., None], nose[:, None] + g * (a[:, sl, :2] - nose[:, None]), a[:, sl, :2])
    return out.astype(np.float32)


def hand_jitter(a, rng, rot=12, scale=0.1, noise=0.04):
    out = a.copy()
    for h in HANDS:
        hp = present(a[:, h:h + 21])
        if not hp.any():
            continue
        th = np.deg2rad(rng.uniform(-rot, rot))
        s = 1 + rng.uniform(-scale, scale)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * s
        w = a[:, h, :2][:, None]
        palm = np.linalg.norm(a[:, h + 9, :2] - a[:, h, :2], axis=-1)[:, None, None]
        xy = (a[:, h:h + 21, :2] - w) @ R.T + w
        xy = xy + rng.normal(0, noise, xy.shape) * palm
        out[:, h:h + 21, :2] = np.where(hp[..., None], xy, 0)
        out[:, h:h + 21, 2] = np.where(hp, a[:, h:h + 21, 2] * s, 0)
    return out.astype(np.float32)


def temporal_noise(a, rng, sigma=0.004):
    n = len(a)
    k = max(1, int(rng.integers(2, 6)))
    noise = rng.normal(0, sigma, (n + k, a.shape[1], 2)).cumsum(0)
    noise = noise[k:] - noise[:-k]           # band-limited wobble
    return _apply_xy(a, lambda xy: xy + noise / np.sqrt(k)).astype(np.float32)


def drop_detections(a, rng, p_hand=0.08, p_face=0.04, burst=0.3):
    out = a.copy()
    n = len(a)
    for h in HANDS:
        m = rng.random(n) < p_hand
        if rng.random() < burst and n > 4:                    # a short burst of lost tracking
            s = rng.integers(0, n - 2)
            m[s:s + rng.integers(2, 6)] = True
        out[m, h:h + 21] = 0
    m = rng.random(n) < p_face
    out[m, C.FACE_START:] = 0
    return out


def speed(a, factor):
    """factor > 1 -> faster signing (fewer frames)."""
    if len(a) < 2:
        return a
    t = np.arange(len(a)) / (C.FPS * factor)
    return resample(t, a)


def to_length(a, n):
    if len(a) == n or len(a) < 2:
        return a
    return resample(np.linspace(0, (n - 1) / C.FPS, len(a)), a)[:n]


def camera_fps(a, rng, cam_fps):
    """Simulate what the app produces when the camera/MediaPipe only runs at
    cam_fps with jittery timestamps: sample, then resample with the app's rule."""
    n = len(a)
    if n < 3:
        return a
    dur = (n - 1) / C.FPS
    times = np.arange(0, dur + 1e-9, 1.0 / cam_fps)
    times = np.clip(times + rng.normal(0, 0.15 / cam_fps, len(times)), 0, dur)
    times = np.maximum.accumulate(times)
    times[0] = 0
    idx = times * C.FPS
    lo = np.floor(idx).astype(int).clip(0, n - 1)
    hi = (lo + 1).clip(0, n - 1)
    w = (idx - lo)[:, None, None]
    pl, ph = present(a[lo]), present(a[hi])
    both = (pl & ph)[..., None]
    samp = np.where(both, a[lo] * (1 - w) + a[hi] * w, np.where(w < 0.5, a[lo], a[hi]))
    out = resample(times, samp.astype(np.float32))
    if len(out) >= n:
        return out[:n]
    pad = np.repeat(out[-1:], n - len(out), 0)
    return np.concatenate([out, pad], 0)


def deployment_augment(a, rng, strong=True):
    """Window-level augmentation (applied to the whole composed window)."""
    if rng.random() < 0.5:
        a = mirror(a)
    a = anthropometric(a, rng)
    a = affine(a, rng)
    a = temporal_noise(a, rng)
    if rng.random() < 0.35:
        a = camera_fps(a, rng, rng.uniform(8, 15))
    if strong:
        a = drop_detections(a, rng)
    return a
