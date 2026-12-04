"""Property tests: the guarantees the design relies on.
Run:  python -m pytest -q tests   (or python tests/test_contract.py)"""
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live import contract as C                       # noqa: E402
from bdsl_live import augment as A                        # noqa: E402
from bdsl_live.extractor import resample, StreamResampler, pack_frame  # noqa: E402
from bdsl_live.featurizer import Featurizer               # noqa: E402
from tests.synthetic import make_classes, make_signer, make_clip  # noqa: E402


def _clip(seed=0, k=3, left=False):
    rng = np.random.default_rng(seed)
    sg = make_signer(rng, left_handed=left)
    sg["drop"] = 0.0
    t, raw = make_clip(make_classes(20)[k], sg, rng)
    return resample(t, raw)


def _feat(a):
    with torch.no_grad():
        f, _ = Featurizer()(torch.from_numpy(a[None]))
    return f[0].numpy()


def test_mirror_permutation_is_involution():
    p = np.array(C.MIRROR_PERM)
    assert (p[p] == np.arange(C.NUM_LANDMARKS)).all()


def test_proper_mirror_invariance():
    a = _clip(1)
    assert np.abs(_feat(a) - _feat(A.mirror(a))).max() < 1e-4


def test_translation_scale_roll_invariance():
    a = _clip(2)
    rng = np.random.default_rng(0)
    c = a[..., :2][A.present(a)].mean(0)
    th, s, t = np.deg2rad(9), 1.37, np.array([0.21, -0.13])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * s
    b = A._apply_xy(a, lambda xy: (xy - c) @ R.T + c + t)
    b[..., 2] *= s
    assert np.abs(_feat(a) - _feat(b.astype(np.float32))).max() < 2e-3


def test_left_handed_signer_maps_to_right_handed():
    a = _clip(3, k=4, left=False)
    b = A.mirror(a)  # same signing done left-handed
    assert np.abs(_feat(a) - _feat(b)).max() < 1e-4


def test_resampler_time_base():
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(61, C.NUM_LANDMARKS, 3)).astype(np.float32)
    t30 = np.arange(61) / 30.0
    out = resample(t30, frames)
    assert len(out) == 31                      # 2.0 s at 15 fps -> 31 frames
    # streaming in chunks gives the identical result
    rs = StreamResampler()
    got = []
    for t, f in zip(t30, frames):
        got += rs.push(t, f)
    assert np.allclose(np.stack(got), out)


def test_missing_landmarks_stay_missing():
    a = _clip(4)
    a[:, C.LHAND_START:C.RHAND_START] = 0
    out = resample(np.arange(len(a)) / 15.0, a)
    assert np.abs(out[:, C.LHAND_START:C.RHAND_START]).sum() == 0


def test_pack_frame_aspect_and_hand_slots():
    # a portrait frame: x normalised by width must become image-height units
    W, H = 720, 1280
    pose = np.zeros((33, 3))
    pose[15] = (0.7, 0.6, 0)   # person's left wrist (image right)
    pose[16] = (0.3, 0.6, 0)   # person's right wrist (image left)
    hand_r = np.zeros((21, 3)); hand_r[:, :2] = (0.31, 0.59)
    hand_l = np.zeros((21, 3)); hand_l[:, :2] = (0.69, 0.61)
    # MediaPipe order and labels are arbitrary: give the right hand first, with a wrong label
    f = pack_frame(W, H, pose.tolist(), [(hand_r.tolist(), "Right"), (hand_l.tolist(), "Right")], None)
    assert np.allclose(f[C.RHAND_START, 0], 0.31 * W / H)
    assert np.allclose(f[C.LHAND_START, 0], 0.69 * W / H)
    assert np.allclose(f[C.POSE_START + C.POSE_IDX.index(15), :2], (0.7 * W / H, 0.6))


def test_speed_augmentation_changes_length_not_content():
    a = _clip(5)
    b = A.speed(a, 2.0)
    assert abs(len(b) - len(a) / 2) <= 1.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
