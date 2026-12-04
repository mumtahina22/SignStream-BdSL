"""
Dataset storage and Synthetic Stream Composition (SSC).

Isolated-sign datasets contain neatly trimmed clips, but a live camera sees a
continuous stream: rest poses, the hands coming up, transitions, the tail of
the previous word, fidgeting. SSC builds that stream during training: each
sample is a clip placed into synthetic idle periods, interpolated transitions
and fragments of other signs, with per-frame activity labels. A quarter of the
samples contain no complete sign at all and are labelled "no sign".
Most windows are cut exactly the way the live decoder cuts them, so the
classifier is trained on the same kind of input it will receive in the app.
"""
import numpy as np
import torch

from . import contract as C
from . import augment as A

IGNORE = -1.0


class ClipStore:
    """All clips in one file: frames [N, L, 3] float32 at contract FPS."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.frames = z["frames"]
        self.offsets = z["offsets"]
        self.labels = z["labels"].astype(np.int64)
        self.signers = z["signers"].astype(str)
        self.clip_ids = z["clip_ids"].astype(str)
        self.classes = [str(c) for c in z["classes"]]

    def __len__(self):
        return len(self.labels)

    def clip(self, i):
        return self.frames[self.offsets[i]:self.offsets[i + 1]]

    @staticmethod
    def save(path, clips, labels, signers, clip_ids, classes):
        offsets = np.concatenate([[0], np.cumsum([len(c) for c in clips])]).astype(np.int64)
        np.savez_compressed(path, frames=np.concatenate(clips).astype(np.float32), offsets=offsets,
                            labels=np.asarray(labels, np.int64), signers=np.asarray(signers),
                            clip_ids=np.asarray(clip_ids), classes=np.asarray(classes))


# ---------------------------------------------------------------------------
# stream building blocks
# ---------------------------------------------------------------------------
def _shoulders(f):
    p = np.abs(f).sum(-1) > 0
    if p[C.S_LSH] and p[C.S_RSH]:
        l, r = f[C.S_LSH, :2], f[C.S_RSH, :2]
        return (l + r) / 2, max(np.linalg.norm(l - r), 1e-3)
    if p[C.S_FNOSE]:
        return f[C.S_FNOSE, :2] + np.array([0, 0.25]), 0.3
    return None, None


def ref_frame(clip):
    for f in clip:
        c, _ = _shoulders(f)
        if c is not None:
            return f
    return clip[0]


def align(piece, ref):
    """Move/scale another clip so its body matches the reference frame."""
    c0, w0 = _shoulders(ref_frame(piece))
    c1, w1 = _shoulders(ref)
    if c0 is None or c1 is None:
        return piece
    s = w1 / w0
    out = A._apply_xy(piece, lambda xy: (xy - c0) * s + c1).astype(np.float32)
    out[..., 2] *= s
    return out


def transition(fa, fb, n):
    if n <= 0:
        return np.zeros((0, C.NUM_LANDMARKS, 3), np.float32)
    w = (np.arange(1, n + 1) / (n + 1))[:, None, None]
    pa, pb = A.present(fa), A.present(fb)
    both = (pa & pb)[None, :, None]
    lin = fa[None] * (1 - w) + fb[None] * w
    near = np.where(w < 0.5, fa[None], fb[None])
    return np.where(both, lin, near).astype(np.float32)


def idle(ref, n, rng, mode, hand_src=None):
    """Synthetic 'not signing' frames built from a reference frame of the signer."""
    out = np.repeat(ref[None], n, 0).copy()
    out[:, C.LHAND_START:C.FACE_START] = 0
    c, w = _shoulders(ref)
    if c is None:
        return out
    rest = {}
    for side, (el, wr, hs) in {"l": (3, 5, C.LHAND_START), "r": (4, 6, C.RHAND_START)}.items():
        sh = ref[C.S_LSH if side == "l" else C.S_RSH, :2]
        dx = (sh[0] - c[0]) * rng.uniform(0.3, 0.9)
        wrist = np.array([c[0] + dx, c[1] + w * rng.uniform(1.2, 1.9)])
        out[:, C.POSE_START + el, :2] = (sh + wrist) / 2 + np.array([dx * 0.3, 0])
        out[:, C.POSE_START + wr, :2] = wrist
        out[:, C.POSE_START + el, 2] = ref[C.POSE_START + el, 2] if ref[C.POSE_START + el].any() else 0.01
        out[:, C.POSE_START + wr, 2] = 0.01
        rest[hs] = wrist
    if mode in ("rest", "fidget") and hand_src is not None:
        for hs, wrist in rest.items():
            h = hand_src[:, hs:hs + 21]
            ok = np.where(A.present(h).all(-1))[0]
            if len(ok) == 0:
                continue
            hand = h[rng.choice(ok)].copy()
            hand[:, :2] += wrist - hand[0, :2]
            out[:, hs:hs + 21] = hand
            if mode == "fidget":
                walk = rng.normal(0, 0.012 * w, (n, 2)).cumsum(0)
                walk -= walk.mean(0)
                out[:, hs:hs + 21, :2] += walk[:, None]
                out[:, C.POSE_START + (5 if hs == C.LHAND_START else 6), :2] += walk
    sway = rng.normal(0, 0.0015, (n, 2)).cumsum(0)
    p = A.present(out)
    out[..., :2] = np.where(p[..., None], out[..., :2] + sway[:, None], 0)
    return out.astype(np.float32)


class Composer:
    """Builds training/eval windows from a ClipStore."""

    def __init__(self, store, indices, p_none=0.25, train=True, ssc=True):
        self.ssc = ssc   # False = ablation: plain clips, no stream composition / no-sign class
        self.s = store
        self.idx = np.asarray(indices)
        self.p_none = p_none
        self.train = train
        self.none_label = len(store.classes)
        self.by_signer = {}
        for i in self.idx:
            self.by_signer.setdefault(store.signers[i], []).append(i)

    def _other(self, i, rng, different=True):
        pool = self.by_signer[self.s.signers[i]]
        for _ in range(10):
            j = pool[rng.integers(len(pool))]
            if not different or self.s.labels[j] != self.s.labels[i]:
                return j
        return self.idx[rng.integers(len(self.idx))]

    def _piece(self, i, rng):
        a = self.s.clip(i)
        if self.train:
            a = A.speed(a, rng.uniform(0.7, 1.4))
            a = A.hand_jitter(a, rng)
        return fit_window(a)

    def sample(self, i, rng):
        main = self._piece(i, rng)
        if not self.ssc:
            win = A.deployment_augment(main, rng) if self.train else main
            return win.astype(np.float32), np.ones(len(win), np.float32), int(self.s.labels[i])
        ref = ref_frame(main)
        mode = lambda: rng.choice(["absent", "rest", "fidget"], p=[0.45, 0.35, 0.2])
        parts = []  # (frames, activity)

        def add(x, act):
            if len(x):
                parts.append((x, np.full(len(x), act, np.float32)))

        negative = rng.random() < self.p_none
        if negative:
            kind = rng.integers(3)
            pre = idle(ref, int(rng.integers(6, 30)), rng, mode(), main)
            add(pre, 0)
            if kind > 0:  # a fragment of a sign (beginning or end) -> not a complete word
                src = main if kind == 1 else align(self._piece(self._other(i, rng, False), rng), ref)
                frac = rng.uniform(0.15, 0.45)
                k = max(2, int(len(src) * frac))
                frag = src[:k] if rng.random() < 0.5 else src[-k:]
                add(transition(pre[-1], frag[0], int(rng.integers(2, 6))), 0)
                add(frag, 1)
                post = idle(ref, int(rng.integers(4, 20)), rng, mode(), main)
                add(transition(frag[-1], post[0], int(rng.integers(2, 6))), 0)
                add(post, 0)
            label = self.none_label
        else:
            pre = idle(ref, int(rng.integers(0, 16)) + 1, rng, mode(), main)
            add(pre, 0)
            last = pre[-1]
            if rng.random() < 0.3:  # tail of the previous word
                o = align(self._piece(self._other(i, rng), rng), ref)
                k = max(2, int(len(o) * rng.uniform(0.15, 0.4)))
                add(transition(last, o[-k], int(rng.integers(2, 5))), 0)
                add(o[-k:], 1)
                last = o[-1]
            add(transition(last, main[0], int(rng.integers(2, 7))), 0)
            s0 = sum(len(x) for x, _ in parts)
            add(main, 1)
            s1 = s0 + len(main)
            post = idle(ref, int(rng.integers(0, 14)) + 1, rng, mode(), main)
            add(transition(main[-1], post[0], int(rng.integers(2, 7))), 0)
            add(post, 0)
            if rng.random() < 0.2:  # start of the next word
                o = align(self._piece(self._other(i, rng), rng), ref)
                k = max(2, int(len(o) * rng.uniform(0.15, 0.35)))
                add(transition(post[-1], o[0], int(rng.integers(2, 5))), 0)
                add(o[:k], 1)
            label = int(self.s.labels[i])

        seq = np.concatenate([x for x, _ in parts])
        act = np.concatenate([a for _, a in parts])
        n = len(seq)
        W = C.WINDOW
        if negative:
            L = int(rng.integers(min(n, 10), min(n, W) + 1))
            st = int(rng.integers(0, n - L + 1))
        elif rng.random() < 0.55:  # cut exactly like the live decoder: segment +- a few frames
            st = max(0, s0 - int(rng.integers(0, 6)))
            en = min(n, s1 + int(rng.integers(0, 6)))
            st, L = st, min(en - st, W)
        else:
            L = min(n, W)
            lo, hi = max(0, s1 - L), min(s0, n - L)
            st = int(rng.integers(lo, hi + 1)) if hi >= lo else max(0, s0)
            L = min(L, n - st)
        win, act = seq[st:st + L], act[st:st + L].copy()
        # boundary frames are ambiguous -> ignored by the activity loss
        edge = np.where(np.diff(act) != 0)[0]
        for e in edge:
            act[max(0, e - 1):e + 2] = IGNORE
        if self.train:
            win = A.deployment_augment(win, rng)
        return win.astype(np.float32), act, label


class StreamDataset(torch.utils.data.Dataset):
    def __init__(self, composer, epoch_size=None):
        self.c = composer
        self.n = epoch_size or len(composer.idx)
        self.calls = 0

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        self.calls += 1
        rng = np.random.default_rng([torch.initial_seed() % (2 ** 32), k, self.calls])
        i = self.c.idx[k % len(self.c.idx)] if self.n == len(self.c.idx) else self.c.idx[rng.integers(len(self.c.idx))]
        return self.c.sample(i, rng)


def collate(batch):
    T = max(len(x) for x, _, _ in batch)
    B = len(batch)
    lm = np.zeros((B, T, C.NUM_LANDMARKS, 3), np.float32)
    act = np.full((B, T), IGNORE, np.float32)
    y = np.zeros(B, np.int64)
    for b, (x, a, l) in enumerate(batch):
        lm[b, :len(x)] = x
        act[b, :len(a)] = a
        y[b] = l
    return torch.from_numpy(lm), torch.from_numpy(act), torch.from_numpy(y)


def fit_window(a):
    """Clips longer than the window are time-compressed, as in training."""
    return A.to_length(a, C.WINDOW - 4) if len(a) > C.WINDOW - 4 else a


def clip_batch(store, indices):
    """Plain clips (no composition/augmentation) for isolated evaluation."""
    items = []
    for i in indices:
        a = fit_window(store.clip(i))
        items.append((a, np.ones(len(a), np.float32), int(store.labels[i])))
    return collate(items)
