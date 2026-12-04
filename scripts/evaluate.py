"""
The evaluation that predicts app behaviour. Run once on the TEST signers.

  1. Isolated top-1/top-5 on unseen signers (comparable to papers)
  2. Robustness: the same clips under deployment shifts (mirror, low fps,
     distance, tilt, lost hand tracking)
  3. Live streaming: test clips chained into continuous streams with rest
     periods, fidgeting and transitions, decoded by the REAL LiveDecoder.
     Reports word recall/precision, top-3 hit rate, latency and false
     triggers per minute while the person is not signing.
  4. Personalisation: accuracy after a user records 3 examples per word.

  python scripts/evaluate.py --model export/signstream.onnx --data bdslw60.npz --splits splits.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live import contract as C                                        # noqa: E402
from bdsl_live import augment as A                                         # noqa: E402
from bdsl_live.data import ClipStore, idle, transition, ref_frame, align, fit_window  # noqa: E402
from bdsl_live.decoder import LiveDecoder, Personalizer, DecoderConfig     # noqa: E402


def make_runner(path):
    if path.endswith(".onnx"):
        import onnxruntime as ort
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return lambda x: s.run(None, {"landmarks": x.astype(np.float32)})
    from bdsl_live.model import SignStream
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = SignStream(**ck["config"])
    m.load_state_dict(ck["model"])
    m.eval()

    def run(x):
        with torch.no_grad():
            return [t.numpy() for t in m(torch.from_numpy(x.astype(np.float32)))]
    return run


def isolated(run, store, idx, nc, transform=None, seed=0):
    rng = np.random.default_rng(seed)
    t1 = t5 = 0
    for i in idx:
        a = store.clip(i)
        if transform is not None:
            a = transform(a, rng)
        p = run(fit_window(a)[None])[0][0][:nc]
        top = np.argsort(-p)[:5]
        t1 += top[0] == store.labels[i]
        t5 += store.labels[i] in top
    return t1 / len(idx), t5 / len(idx)


SHIFTS = {
    "mirror (selfie camera / left-handed)": lambda a, r: A.mirror(a),
    "camera at 10 fps": lambda a, r: A.camera_fps(a, r, 10),
    "far from camera (0.6x size)": lambda a, r: A._apply_xy(a, lambda xy: xy * 0.6 + 0.3),
    "phone tilted 12 deg": lambda a, r: A.affine(a, r, scale=(1, 1), rot=12, shift=0.0, stretch=0),
    "hand tracking lost 15% of frames": lambda a, r: A.drop_detections(a, r, p_hand=0.15, p_face=0.05),
}


def build_stream(store, idx, rng, n_signs=12):
    """A continuous stream for one signer: rest -> sign -> rest ... with GT intervals (s)."""
    order = rng.choice(idx, size=min(n_signs, len(idx)), replace=False)
    ref = ref_frame(store.clip(order[0]))
    parts, gt, t = [], [], 0
    for i in order:
        clip = align(store.clip(i), ref)
        mode = rng.choice(["absent", "rest", "fidget"], p=[0.5, 0.3, 0.2])
        rest = idle(ref, int(rng.uniform(0.6, 2.0) * C.FPS), rng, mode, clip)
        parts += [rest, transition(rest[-1], clip[0], int(rng.integers(3, 7)))]
        t += len(parts[-2]) + len(parts[-1])
        parts.append(clip)
        gt.append((t / C.FPS, (t + len(clip)) / C.FPS, int(store.labels[i])))
        t += len(clip)
        tail = transition(clip[-1], rest[0], int(rng.integers(3, 7)))
        parts.append(tail)
        t += len(tail)
    end = idle(ref, int(1.5 * C.FPS), rng, "absent", None)
    parts.append(end)
    return np.concatenate(parts).astype(np.float32), gt


def idle_stream(store, idx, rng, seconds=60):
    ref = ref_frame(store.clip(idx[0]))
    parts = []
    while sum(len(p) for p in parts) < seconds * C.FPS:
        mode = rng.choice(["absent", "rest", "fidget"], p=[0.3, 0.3, 0.4])
        src = store.clip(idx[rng.integers(len(idx))])
        parts.append(idle(ref, int(rng.uniform(2, 6) * C.FPS), rng, mode, src))
    return np.concatenate(parts)


def decode(run, classes, stream, cam_fps, rng, cfg=None, pers=None):
    """Feed the stream like a camera would: irregular timestamps at cam_fps."""
    dec = LiveDecoder(run, classes, cfg, pers)
    dur = (len(stream) - 1) / C.FPS
    times = np.arange(0, dur, 1 / cam_fps)
    times = np.maximum.accumulate(np.clip(times + rng.normal(0, 0.1 / cam_fps, len(times)), 0, dur))
    events = []
    for t in times:
        k = min(int(round(t * C.FPS)), len(stream) - 1)
        for e in dec.push(float(t), stream[k]):
            events.append((float(t), e))
    events += [(dur, e) for e in dec.flush()]
    return events


def score(events, gt, classes):
    used, hit, top3, lat = set(), 0, 0, []
    words = [(t, e) for t, e in events if e.kind == "word"]
    for gi, (s, e_, y) in enumerate(gt):
        cands = [(t, e) for t, e in events if e.t_end > s - 0.2 and e.t_start < e_ + 0.2 and id(e) not in used]
        if not cands:
            continue
        t, ev = max(cands, key=lambda te: min(te[1].t_end, e_) - max(te[1].t_start, s))
        used.add(id(ev))
        if ev.kind == "word" and ev.label == classes[y]:
            hit += 1
            lat.append(t - e_)
        if classes[y] in [c for c, _ in ev.top3]:
            top3 += 1
    correct = hit
    return dict(signs=len(gt), correct=correct, emitted_words=len(words), top3=top3, latency=lat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".onnx or best.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--prototypes", default="", help="prototypes.json from export (enables personalisation test)")
    ap.add_argument("--streams", type=int, default=4, help="streams per signer")
    ap.add_argument("--cam-fps", type=float, default=24)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    store = ClipStore(args.data)
    sp = json.load(open(args.splits))
    idx = sp["index"][args.split]
    signers = np.array(sp.get("clip_signers", store.signers))
    classes, nc = store.classes, len(store.classes)
    run = make_runner(args.model)
    rep = {"split": args.split, "signers": sorted(set(str(s) for s in signers[idx]))}

    print(f"== {args.split} signers {rep['signers']} ({len(idx)} clips, {nc} words) ==")
    t1, t5 = isolated(run, store, idx, nc)
    rep["isolated"] = {"top1": t1, "top5": t5}
    print(f"1. isolated (unseen signers): top-1 {t1:.3f}  top-5 {t5:.3f}")
    per = {}
    for s in rep["signers"]:
        ii = [i for i in idx if signers[i] == s]
        per[s] = float(isolated(run, store, ii, nc)[0])
    rep["per_signer_top1"] = per
    print("   per signer top-1:", {k: round(v, 3) for k, v in per.items()})

    print("2. robustness (top-1):")
    rep["robustness"] = {}
    for name, fn in SHIFTS.items():
        r1, _ = isolated(run, store, idx, nc, fn)
        rep["robustness"][name] = r1
        print(f"   {name:36s} {r1:.3f}  ({r1 - t1:+.3f})")

    print(f"3. live stream decoding (camera {args.cam_fps:g} fps, real LiveDecoder):")
    rng = np.random.default_rng(0)
    agg = defaultdict(float)
    lat = []
    for s in rep["signers"]:
        ii = [i for i in idx if signers[i] == s]
        for _ in range(args.streams):
            stream, gt = build_stream(store, ii, rng)
            r = score(decode(run, classes, stream, args.cam_fps, rng), gt, classes)
            for k in ("signs", "correct", "emitted_words", "top3"):
                agg[k] += r[k]
            lat += r["latency"]
        idle_s = idle_stream(store, ii, rng, 60)
        ev = decode(run, classes, idle_s, args.cam_fps, rng)
        agg["false_words"] += sum(e.kind == "word" for _, e in ev)
        agg["idle_minutes"] += len(idle_s) / C.FPS / 60
    rec = agg["correct"] / agg["signs"]
    prec = agg["correct"] / max(agg["emitted_words"], 1)
    rep["streaming"] = {"word_recall": rec, "word_precision": prec, "top3_hit": agg["top3"] / agg["signs"],
                        "median_latency_s": float(np.median(lat)) if lat else None,
                        "false_words_per_min_idle": agg["false_words"] / agg["idle_minutes"]}
    for k, v in rep["streaming"].items():
        print(f"   {k:26s} {v if v is None else round(v, 3)}")

    if args.prototypes:
        P = json.load(open(args.prototypes, encoding="utf-8"))
        print("4. personalisation (3 examples per word from the same user):")
        g0 = g1 = n = 0
        for s in rep["signers"]:
            pers = Personalizer(np.array(P["W"]), P["scale"], P["temperature"])
            ii = [i for i in idx if signers[i] == s]
            by = defaultdict(list)
            for i in ii:
                by[int(store.labels[i])].append(i)
            enrol, rest = [], []
            for c, lst in by.items():
                enrol += lst[:3]
                rest += lst[3:]
            for i in enrol:
                _, _, e = run(fit_window(store.clip(i))[None])
                pers.add(int(store.labels[i]), e[0])
            for i in rest:
                p, _, e = run(fit_window(store.clip(i))[None])
                g0 += np.argmax(p[0][:nc]) == store.labels[i]
                g1 += np.argmax(pers.rescore(p[0], e[0])[:nc]) == store.labels[i]
                n += 1
        rep["personalisation"] = {"before": g0 / n, "after": g1 / n}
        print(f"   top-1 {g0 / n:.3f} -> {g1 / n:.3f} on the remaining clips")

    if args.out:
        json.dump(rep, open(args.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
