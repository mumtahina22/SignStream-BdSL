"""
Live decoder: turns a stream of landmark frames into word events.

This is the reference implementation of the app logic. The streaming
evaluation runs exactly this code, so the offline number measures what the
app will do. Port it 1:1 to Kotlin/Swift/JS (it is ~150 lines of plain logic).

  camera frames --(timestamps)--> StreamResampler (fixed FPS)
     -> every STEP frames run the model on the last WINDOW frames
     -> per-frame activity (finalised LOOKAHEAD frames behind the newest)
     -> hysteresis segmenter: ON for >= on_frames, OFF for >= off_frames
     -> when a segment closes: classify [start-PAD, end+PAD] once
     -> accept / "unsure" (show top-3) / reject, optionally re-scored with the
        user's own examples (Personalizer)
"""
from dataclasses import dataclass, field

import numpy as np

from . import contract as C
from .extractor import StreamResampler


@dataclass
class DecoderConfig:
    step: int = 2            # run the model every 2 frames (7.5 Hz)
    lookahead: int = 3       # activity of a frame is read 3 frames later
    on: float = 0.55
    off: float = 0.35
    on_frames: int = 2
    off_frames: int = 4      # ~0.27 s of stillness closes a word
    min_frames: int = 5      # ignore blips shorter than 0.33 s
    pad: int = 3
    accept: float = 0.45     # emit a word above this confidence
    unsure: float = 0.20     # otherwise show top-3 as suggestions


@dataclass
class Event:
    kind: str                # "word" | "unsure"
    label: str
    confidence: float
    top3: list
    t_start: float
    t_end: float
    embedding: np.ndarray = field(repr=False, default=None)


class Personalizer:
    """Adds a user's own examples as prototypes (no retraining).
    W: [C, E] class directions from the model, scale/temperature from export."""

    def __init__(self, W, scale, temperature, beta=1.0):
        self.W = W / np.linalg.norm(W, axis=1, keepdims=True)
        self.scale, self.T, self.beta = scale, temperature, beta
        self.sums = {}

    def add(self, label_idx, emb):
        s, n = self.sums.get(label_idx, (0.0, 0))
        self.sums[label_idx] = (s + emb, n + 1)

    def protos(self):
        P = self.W.copy()
        for c, (s, n) in self.sums.items():
            u = s / n
            v = self.W[c] + self.beta * n / (n + 1) * u / (np.linalg.norm(u) + 1e-8)
            P[c] = v / np.linalg.norm(v)
        return P

    def rescore(self, probs, emb):
        if not self.sums:
            return probs
        nc = len(self.W)
        logp = np.log(np.clip(probs, 1e-12, 1))
        z_old = self.scale * (self.W @ emb) / self.T
        k = int(np.argmax(probs[:nc]))
        K = logp[k] - z_old[k]                       # recover the softmax offset
        z = np.empty(nc + 1)
        z[:nc] = self.scale * (self.protos() @ emb) / self.T
        z[nc] = logp[nc] - K
        z -= z.max()
        e = np.exp(z)
        return e / e.sum()


class LiveDecoder:
    def __init__(self, run_model, classes, cfg=None, personalizer=None):
        """run_model(lm[1,T,L,3] float32) -> (probs[1,C+1], activity[1,T], emb[1,E])"""
        self.run = run_model
        self.classes = list(classes)
        self.cfg = cfg or DecoderConfig()
        self.pers = personalizer
        self.reset()

    def reset(self):
        self.rs = StreamResampler(C.FPS)
        self.frames = {}            # abs index -> frame
        self.act = {}               # abs index -> finalised activity
        self.n = 0                  # number of resampled frames
        self.t0 = None
        self.next_final = 0
        self.state, self.cnt, self.start = "idle", 0, 0
        self.last_activity = 0.0

    def push(self, t, frame):
        if self.t0 is None:
            self.t0 = t
        events = []
        for f in self.rs.push(t, frame):
            self.frames[self.n] = f
            self.n += 1
            if self.n % self.cfg.step == 0:
                events += self._infer()
        for k in [k for k in self.frames if k < self.n - 4 * C.WINDOW]:
            del self.frames[k]
            self.act.pop(k, None)
        return events

    def flush(self):
        """End of stream: finalise remaining frames and close an open segment."""
        events = self._infer(final=True) if self.n else []
        if self.state == "active":
            events += self._close(self.n)
        return events

    def _window(self, a, b):
        return np.stack([self.frames[k] for k in range(a, b)])[None].astype(np.float32)

    def _infer(self, final=False):
        cfg = self.cfg
        lo = max(0, self.n - C.WINDOW)
        _, act, _ = self.run(self._window(lo, self.n))
        act = act[0]
        upto = self.n if final else self.n - cfg.lookahead
        ev = []
        while self.next_final < upto:
            i = self.next_final
            a = float(act[i - lo]) if i >= lo else 0.0
            self.act[i] = a
            self.last_activity = a
            ev += self._segment(i, a)
            self.next_final += 1
        return ev

    def _segment(self, i, a):
        cfg = self.cfg
        if self.state == "idle":
            self.cnt = self.cnt + 1 if a > cfg.on else 0
            if self.cnt >= cfg.on_frames:
                self.state, self.start, self.cnt = "active", i - cfg.on_frames + 1, 0
            return []
        self.cnt = self.cnt + 1 if a < cfg.off else 0
        if self.cnt >= cfg.off_frames:
            return self._close(i - self.cnt + 1)
        if i - self.start >= C.WINDOW - 2 * cfg.pad:     # very long segment: classify and restart
            return self._close(i + 1)
        return []

    def _close(self, end):
        cfg = self.cfg
        start = self.start
        self.state, self.cnt = "idle", 0
        if end - start < cfg.min_frames:
            return []
        a = max(0, start - cfg.pad, min(self.frames))
        b = min(self.n, end + cfg.pad)
        probs, _, emb = self.run(self._window(a, b))
        probs, emb = probs[0], emb[0]
        if self.pers is not None:
            probs = self.pers.rescore(probs, emb)
        nc = len(self.classes)
        order = np.argsort(-probs[:nc])[:3]
        top3 = [(self.classes[j], float(probs[j])) for j in order]
        best, conf, none = order[0], float(probs[order[0]]), float(probs[nc])
        t_s, t_e = self.t0 + start / C.FPS, self.t0 + end / C.FPS
        if conf >= cfg.accept and conf > none:
            return [Event("word", self.classes[best], conf, top3, t_s, t_e, emb)]
        if conf >= cfg.unsure:
            return [Event("unsure", self.classes[best], conf, top3, t_s, t_e, emb)]
        return []
