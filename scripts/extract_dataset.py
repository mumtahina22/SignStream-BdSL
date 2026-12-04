"""
Videos -> landmark clips (ClipStore .npz), using the SAME extractor as the app.

Expected layout:  DATA_DIR/<word>/<video files>   (BdSLW60 video clips layout)
The signer id is parsed from the file name (BdSLW60 uses e.g. U11W1F...: user 11).

  python scripts/extract_dataset.py --data /kaggle/input/.../bdslw60videoclips \
      --models ./mp_models --out bdslw60.npz --workers 4

Robust for long runs:
  * progress with speed and time left every 100 videos
  * MediaPipe's log spam from the workers is hidden (use --verbose to see it)
  * worker processes are recycled regularly, so memory cannot pile up
  * partial results are saved every --save-every videos; if the run stops,
    run the SAME command again and it continues where it stopped
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live.extractor import resample                    # noqa: E402
from bdsl_live.data import ClipStore                        # noqa: E402
from bdsl_live import contract as C                        # noqa: E402

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
ARGS = None


class _FakeExtractor:
    """Testing hook only (BDSL_FAKE_EXTRACTOR=1): no MediaPipe needed."""

    def __init__(self, *a, **k):
        self.rng = np.random.default_rng(0)

    def process(self, rgb, ts):
        return self.rng.random((C.NUM_LANDMARKS, 3)).astype(np.float32)

    def close(self):
        pass


def make_extractor(m):
    if os.environ.get("BDSL_FAKE_EXTRACTOR"):
        return _FakeExtractor()
    from bdsl_live.extractor import HolisticExtractor
    return HolisticExtractor(os.path.join(m, "pose_landmarker_full.task"),
                             os.path.join(m, "hand_landmarker.task"),
                             os.path.join(m, "face_landmarker.task"))


def video_landmarks(path, ex):
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 120:
        fps = 30.0
    times, frames, k = [], [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = k / fps                                    # container timestamps are often unreliable
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)      # full resolution, RGB
        frames.append(ex.process(rgb, t * 1000.0))
        times.append(t)
        k += 1
    cap.release()
    if not frames:
        return None
    return resample(np.array(times), np.stack(frames))


def init(args):
    global ARGS
    ARGS = args
    if not args.verbose:                               # silence C++ log spam in this worker
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)


def work(item):
    path, word, signer = item
    ex = None
    try:
        ex = make_extractor(ARGS.models)               # fresh tracker state for every video
        clip = video_landmarks(path, ex)
        return path, word, signer, clip, None
    except Exception as e:                             # keep going, report later
        return path, word, signer, None, f"{type(e).__name__}: {e}"
    finally:
        if ex is not None:
            ex.close()


def list_videos(args):
    words = sorted(d for d in os.listdir(args.data) if os.path.isdir(os.path.join(args.data, d)))
    rx = re.compile(args.signer_regex)
    items, unparsed = [], 0
    for w in words:
        for p in sorted(glob.glob(os.path.join(args.data, w, "**", "*"), recursive=True)):
            if not p.lower().endswith(VIDEO_EXT):
                continue
            m = rx.search(os.path.relpath(p, args.data).replace(w, "", 1))
            if not m:
                unparsed += 1
            items.append((p, w, ("U" + m.group(1)) if m else "UNKNOWN"))
    return words, items, unparsed


def save(args, words, res):
    if res["clips"]:
        tmp = args.out + ".tmp.npz"
        ClipStore.save(tmp, res["clips"], res["labels"], res["signers"], res["ids"], words)
        os.replace(tmp, args.out)
    with open(os.path.splitext(args.out)[0] + "_failed.csv", "w", newline="") as f:
        csv.writer(f).writerows(res["fails"])


def report(args, res):
    clips = res["clips"]
    lens = np.array([len(c) for c in clips]) / C.FPS

    def rate(sl):
        return np.mean([(np.abs(c[:, sl]).sum(-1) > 0).any(-1).mean() for c in clips])
    print(f"saved {len(clips)} clips -> {args.out}; failed {len(res['fails'])}")
    print(f"duration s: median {np.median(lens):.2f}, p95 {np.percentile(lens, 95):.2f}, max {lens.max():.2f} "
          f"(window = {C.WINDOW / C.FPS:.1f} s)")
    print(f"frames with: pose {rate(slice(C.POSE_START, C.LHAND_START)):.2f}, "
          f"left hand {rate(slice(C.LHAND_START, C.RHAND_START)):.2f}, "
          f"right hand {rate(slice(C.RHAND_START, C.FACE_START)):.2f}, face {rate(slice(C.FACE_START, None)):.2f}")
    print("signers:", sorted(set(res["signers"])))
    if res["fails"]:
        print("first failures:", res["fails"][:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True, help="folder with the three .task files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--signer-regex", default=r"U(\d+)", help="first group = signer id")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--restart", action="store_true", help="ignore saved partial results")
    ap.add_argument("--verbose", action="store_true", help="show MediaPipe logs")
    args = ap.parse_args()

    words, items, unparsed = list_videos(args)
    if args.limit:
        items = items[:args.limit]
    print(f"{len(words)} words, {len(items)} videos, signer id not found in {unparsed} names", flush=True)
    if unparsed:
        print("  -> fix --signer-regex, or make_splits.py will infer pseudo-signers (less reliable)")

    res = {"clips": [], "labels": [], "signers": [], "ids": [], "fails": []}
    if os.path.exists(args.out) and not args.restart:          # resume
        s = ClipStore(args.out)
        if s.classes == words:
            res["clips"] = [s.clip(i) for i in range(len(s))]
            res["labels"] = [int(x) for x in s.labels]
            res["signers"], res["ids"] = [str(x) for x in s.signers], [str(x) for x in s.clip_ids]
            done = set(res["ids"])
            items = [it for it in items if os.path.relpath(it[0], args.data) not in done]
            print(f"resuming: {len(done)} videos already done, {len(items)} to go", flush=True)

    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    kw = {"max_tasks_per_child": 50} if sys.version_info >= (3, 11) else {}
    t0, n, total = time.time(), 0, len(items)
    try:
        with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,), **kw) as pool:
            futs = [pool.submit(work, it) for it in items]
            for f in as_completed(futs):
                path, word, signer, clip, err = f.result()
                n += 1
                if clip is None or len(clip) < 3:
                    res["fails"].append((path, err or "too short"))
                else:
                    res["clips"].append(clip)
                    res["labels"].append(words.index(word))
                    res["signers"].append(signer)
                    res["ids"].append(os.path.relpath(path, args.data))
                if n % 100 == 0 or n == total:
                    sp = n / (time.time() - t0)
                    print(f"  {n}/{total}  {sp:.2f} videos/s  ~{(total - n) / max(sp, 1e-9) / 60:.0f} min left"
                          f"  failed {len(res['fails'])}", flush=True)
                if n % args.save_every == 0:
                    save(args, words, res)
    except BrokenProcessPool:
        save(args, words, res)
        print("\nA worker process died (usually out of memory). Partial results are saved.\n"
              "Run the same command again to continue; add --workers 2 if it happens again.", flush=True)
        sys.exit(1)
    save(args, words, res)
    report(args, res)


if __name__ == "__main__":
    main()
