"""Decoder logic with a fake model whose activity = 'right hand visible'."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live import contract as C                     # noqa: E402
from bdsl_live.decoder import LiveDecoder, Personalizer   # noqa: E402

CLASSES = ["a", "b", "c"]


def fake_run(x):
    hand = (np.abs(x[0, :, C.RHAND_START]).sum(-1) > 0).astype(np.float32)
    probs = np.full((1, 4), 0.01, np.float32)
    if hand.sum() > 0:
        k = int(np.round(x[0, hand > 0, C.RHAND_START, 0].mean())) % 3   # class encoded in x
        probs[0, k] = 0.97
    else:
        probs[0, 3] = 0.97
    return probs, hand[None], np.ones((1, 8), np.float32) / np.sqrt(8)


def frames(seconds, cls=None):
    n = int(seconds * 30)
    f = np.zeros((n, C.NUM_LANDMARKS, 3), np.float32)
    f[:, C.S_LSH] = (1.0, 1.0, 0.1)
    f[:, C.S_RSH] = (0.5, 1.0, 0.1)
    if cls is not None:
        f[:, C.RHAND_START:C.RHAND_START + 21] = (cls, 0.5, 0.01)
    return f


def test_two_words_with_pauses():
    seq = np.concatenate([frames(1.0), frames(1.0, 1), frames(0.8), frames(1.4, 2), frames(1.0)])
    dec = LiveDecoder(fake_run, CLASSES)
    ev = []
    for k, f in enumerate(seq):
        ev += [(k / 30, e) for e in dec.push(k / 30, f)]
    ev += [(len(seq) / 30, e) for e in dec.flush()]
    words = [e for _, e in ev if e.kind == "word"]
    assert [w.label for w in words] == ["b", "c"], words
    assert abs(words[0].t_start - 1.0) < 0.25 and abs(words[0].t_end - 2.0) < 0.25
    lat = ev[0][0] - 2.0
    assert 0 < lat < 0.8, lat                     # word shown < 0.8 s after the hands stop


def test_idle_gives_nothing_and_blips_ignored():
    seq = np.concatenate([frames(2.0), frames(0.15, 1), frames(2.0)])
    dec = LiveDecoder(fake_run, CLASSES)
    ev = [e for k, f in enumerate(seq) for e in dec.push(k / 30, f)] + dec.flush()
    assert ev == [], ev


def test_low_frame_rate_camera():
    seq = np.concatenate([frames(1.0), frames(1.2, 0), frames(1.0)])
    dec = LiveDecoder(fake_run, CLASSES)
    ev = []
    for k in range(0, len(seq), 3):              # 10 fps camera
        ev += dec.push(k / 30, seq[k])
    ev += dec.flush()
    assert [e.label for e in ev if e.kind == "word"] == ["a"]


def test_personalizer_is_identity_without_examples_and_recovers_offset():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(3, 8))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    e = rng.normal(size=8)
    e /= np.linalg.norm(e)
    z = np.append(16 * W @ e / 1.3, 0.4)
    p = np.exp(z - z.max())
    p /= p.sum()
    pers = Personalizer(W, 16, 1.3)
    assert np.allclose(pers.rescore(p, e), p)
    pers.add(2, e)                                 # an example of class 2 that looks exactly like e
    q = pers.rescore(p, e)
    assert q[2] > p[2] and abs(q.sum() - 1) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
