"""
Synthetic signers and signs, used ONLY to test the pipeline end to end here
(the real BdSLW60/BdSLW401 videos are not available in this environment).

It produces raw extractor-style frames (contract layout, image-height units,
native camera fps with timestamps, missing = zeros) for signers who differ in
body size, position, distance, camera roll, handedness, speed, noise and
tracking dropouts. Classes differ by trajectory, location, handshape and
mouth; some pairs differ ONLY in handshape, some ONLY in location.
"""
import numpy as np

from bdsl_live import contract as C
from bdsl_live.extractor import resample


def face_template():
    t = {0: (0, 0.33), 17: (0, 0.58), 13: (0, 0.42), 14: (0, 0.47), 1: (0, 0.0), 152: (0, 0.92), 10: (0, -0.8)}
    rng = np.random.default_rng(7)
    for k, (a, b) in enumerate(C.FACE_PAIRS):
        if k < 9:
            x, y = 0.06 + 0.024 * k, 0.33 + 0.025 * (k % 5)
        elif k < 13:
            x, y = 0.05 + 0.03 * (k - 9), 0.44
        elif k < 18:
            x, y = 0.08 + 0.07 * (k - 13), -0.36 - 0.02 * ((k - 13) % 2)
        elif k < 22:
            x, y = 0.12 + 0.07 * (k - 18), -0.2 + 0.02 * (k % 2)
        else:
            x, y = 0.5, 0.1
        t[a] = (-x, y)   # image-left side
        t[b] = (x, y)
    return t


FACE_T = face_template()


def hand_points(wrist, theta, size, curls, spread=1.0, z0=0.0):
    """Right hand, image coords (y down). theta: direction of fingers (rad)."""
    pts = np.zeros((21, 3))
    pts[0, :2] = wrist
    base_ang = np.array([-0.9, -0.3, 0.0, 0.25, 0.5]) * spread
    seg = np.array([[0.35, 0.3, 0.25, 0.22], [0.9, 0.4, 0.25, 0.2], [0.9, 0.45, 0.28, 0.22],
                    [0.85, 0.4, 0.26, 0.2], [0.8, 0.3, 0.2, 0.18]]) * size
    for f in range(5):
        ang = theta + base_ang[f]
        p = np.array(wrist, float)
        z = z0
        for s in range(4):
            if s >= 1:
                ang += curls[f] * 1.2 * (1 if f > 0 else -0.6)
                z -= curls[f] * seg[f, s] * 0.6
            p = p + seg[f, s] * np.array([np.cos(ang), np.sin(ang)])
            idx = C.FINGERS[f][s + 1]
            pts[idx, :2], pts[idx, 2] = p, z
    return pts


def make_classes(n, seed=0):
    rng = np.random.default_rng(seed)
    classes = []
    for k in range(n):
        kf = rng.uniform([-0.3, -1.1], [0.9, 0.9], (3, 2))
        shape = rng.uniform(0, 1, (3, 5))
        orient = rng.uniform(-np.pi, 0, 3)
        classes.append(dict(kf=kf, shape=shape, orient=orient,
                            two=rng.random() < 0.3, mouth=rng.uniform(0, 1), sym=rng.random() < 0.5))
    # confusable groups of 4: same path & orientation, handshapes differ a little;
    # inside each group one pair has the same handshape but a different location
    for k in range(0, n - 3, 4):
        for j in range(1, 4):
            classes[k + j]["kf"] = classes[k]["kf"].copy()
            classes[k + j]["orient"] = classes[k]["orient"].copy()
            classes[k + j]["two"] = classes[k]["two"]
            classes[k + j]["shape"] = np.clip(classes[k]["shape"] + rng.normal(0, 0.3, (3, 5)), 0, 1)
        classes[k + 3]["shape"] = classes[k + 2]["shape"].copy()
        classes[k + 3]["kf"] = classes[k + 2]["kf"] + np.array([0.0, 0.35])
    return classes


def make_signer(rng, left_handed=None, portrait=False):
    aspect = 9 / 16 if portrait else 16 / 9
    return dict(
        aspect=aspect,
        cx=aspect * rng.uniform(0.38, 0.62), cy=rng.uniform(0.5, 0.68),
        sw=rng.uniform(0.2, 0.36), roll=np.deg2rad(rng.uniform(-6, 6)),
        left=(rng.random() < 0.2) if left_handed is None else left_handed,
        hand=rng.uniform(0.11, 0.15), face=rng.uniform(0.32, 0.42),
        speed=rng.uniform(0.8, 1.25), noise=rng.uniform(0.003, 0.008),
        drop=rng.uniform(0.0, 0.06), fps=rng.choice([25, 30]),
        style=rng.normal(0, 0.22, (3, 2)),
        shape_bias=rng.normal(0, 0.12, 5), orient_bias=rng.normal(0, 0.25),
    )


def _smooth(a, b, u):
    u = 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))
    return a + (b - a) * u


def body_frame(sg, dom_wrist, nd_wrist, dom_hand, nd_hand, mouth):
    """Everything in body units (x right on the image, y down), dominant = person's right."""
    f = np.zeros((C.NUM_LANDMARKS, 3))
    pose = {0: (0, -0.95), 11: (0.5, 0), 12: (-0.5, 0)}
    for j, (x, y) in pose.items():
        f[C.POSE_START + C.POSE_IDX.index(j), :2] = (x, y)
    # person's right side is image-left (x<0): dominant hand works on x<0 side
    f[C.POSE_START + C.POSE_IDX.index(16), :2] = dom_wrist
    f[C.POSE_START + C.POSE_IDX.index(15), :2] = nd_wrist
    f[C.POSE_START + C.POSE_IDX.index(14), :2] = ((-0.5, 0) + np.asarray(dom_wrist)) / 2 + (-0.25, 0.15)
    f[C.POSE_START + C.POSE_IDX.index(13), :2] = ((0.5, 0) + np.asarray(nd_wrist)) / 2 + (0.25, 0.15)
    f[C.POSE_START:C.POSE_START + 7, 2] = 0.05
    if dom_hand is not None:
        f[C.RHAND_START:C.RHAND_START + 21] = dom_hand
    if nd_hand is not None:
        f[C.LHAND_START:C.LHAND_START + 21] = nd_hand
    fs = sg["face"] / sg["sw"] * 0.6
    for i, idx in enumerate(C.FACE_IDX):
        x, y = FACE_T[idx]
        if idx in (14, 17):
            y += 0.12 * mouth
        f[C.FACE_START + i, :2] = (x * fs, -0.95 + y * fs)
        f[C.FACE_START + i, 2] = -0.02
    return f


def make_clip(cls, sg, rng, extra_rest=(0.0, 0.0)):
    dur = rng.uniform(1.3, 1.9) / sg["speed"] * rng.uniform(0.9, 1.1)
    pre, post = extra_rest
    total = pre + dur + post
    fps = sg["fps"]
    times = np.arange(0, total, 1 / fps)
    rest_d = np.array([-0.3, 1.8])
    rest_n = np.array([0.3, 1.8])
    kf = cls["kf"] * np.array([-1, 1]) + sg["style"] + rng.normal(0, 0.1, (3, 2))  # dominant side = image-left
    rep_shape = sg["shape_bias"] + rng.normal(0, 0.08, 5)
    hs = sg["hand"] / sg["sw"]
    frames = []
    for t in times:
        u = (t - pre) / dur
        if u < 0 or u > 1:
            d_w, nd_w, curls, th, m = rest_d, rest_n, np.full(5, 0.3), -np.pi / 2, 0
        else:
            ph = np.array([0, 0.15, 0.5, 0.85, 1.0])
            pts = [rest_d, kf[0], kf[1], kf[2], rest_d * 0.6 + kf[2] * 0.4]
            j = min(np.searchsorted(ph, u, side="right") - 1, 3)
            v = (u - ph[j]) / (ph[j + 1] - ph[j])
            d_w = _smooth(np.asarray(pts[j]), np.asarray(pts[j + 1]), v)
            sj = min(max(j - 1, 0), 2)
            sk = min(sj + 1, 2)
            curls = np.clip(_smooth(cls["shape"][sj], cls["shape"][sk], v) + rep_shape, 0, 1)
            th = _smooth(cls["orient"][sj], cls["orient"][sk], v) + sg["orient_bias"]
            m = cls["mouth"] * np.sin(np.pi * u)
            if cls["two"]:
                nd_w = d_w * np.array([-1, 1]) if cls["sym"] else np.array([0.15, 0.55])
            else:
                nd_w = rest_n
        dh = hand_points(d_w, th, hs, curls)
        nh = hand_points(nd_w * np.array([-1, 1]), np.pi - th if cls["two"] else -np.pi / 2, hs,
                         curls if cls["two"] else np.full(5, 0.3))
        nh = nh.copy()
        nh[:, 0] = -nh[:, 0]                                       # left hand = mirror image
        frames.append(body_frame(sg, d_w, nd_w, dh, nh, m))
    a = np.stack(frames)
    if sg["left"]:                                                 # left-handed signer: proper mirror
        a[..., 0] *= -1
        a = a[:, C.MIRROR_PERM]
    # body units -> image (rotate, scale, place), image-height units
    c, s = np.cos(sg["roll"]), np.sin(sg["roll"])
    R = np.array([[c, -s], [s, c]]) * sg["sw"]
    xy = a[..., :2] @ R.T + np.array([sg["cx"], sg["cy"]])
    a[..., :2] = xy + rng.normal(0, sg["noise"], xy.shape)
    a[..., 2] *= sg["sw"]
    out = a.astype(np.float32)
    # visibility: hands below the image are not detected; random tracking drops
    for h in (C.LHAND_START, C.RHAND_START):
        gone = (out[:, h, 1] > 0.98) | (rng.random(len(out)) < sg["drop"])
        out[gone, h:h + 21] = 0
    return times, out


def build_store(n_classes=40, n_signers=14, per_class=5, seed=0):
    rng = np.random.default_rng(seed)
    classes = make_classes(n_classes, seed)
    signers = []
    for k in range(n_signers):
        signers.append(make_signer(rng, left_handed=(k in (3, 12)), portrait=(k == 13)))
    clips, labels, sids, cids = [], [], [], []
    for si, sg in enumerate(signers):
        for ci, cls in enumerate(classes):
            for r in range(per_class):
                t, raw = make_clip(cls, sg, rng)
                clips.append(resample(t, raw))
                labels.append(ci)
                sids.append(f"S{si:02d}")
                cids.append(f"S{si:02d}_W{ci:02d}_{r}")
    names = [f"word{k:02d}" for k in range(n_classes)]
    return clips, labels, sids, cids, names, signers, classes
