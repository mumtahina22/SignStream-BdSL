"""
Teach the app YOUR way of signing (personalisation), and/or collect data.

  # sign "aam" 3 times with a pause between repetitions
  python scripts/record.py --export export/ --mp-models mp_models/ --word aam --count 3 --profile me.json

Each repetition is cut automatically by the model's activity head, embedded,
and appended to the profile. live_demo.py --profile me.json then uses it.
The raw landmark clips are also saved (--save-clips) for later fine-tuning;
record with --word _idle to collect real "not signing" footage.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live.decoder import LiveDecoder        # noqa: E402
from scripts.live_demo import load_runtime, open_extractor  # noqa: E402


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--mp-models", required=True)
    ap.add_argument("--word", required=True)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--profile", default="profile.json")
    ap.add_argument("--save-clips", default="recordings")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=60, help="duration for --word _idle")
    args = ap.parse_args()

    run, contract, cfg, _ = load_runtime(args.export)
    if args.word != "_idle" and args.word not in contract["classes"]:
        sys.exit(f"'{args.word}' is not in the model vocabulary")
    dec = LiveDecoder(run, contract["classes"], cfg)
    ex = open_extractor(args.mp_models)
    cap = cv2.VideoCapture(args.camera)
    os.makedirs(args.save_clips, exist_ok=True)
    got, raw, t0 = [], [], time.monotonic()
    print("Get ready..." if args.word != "_idle" else "Recording idle: move naturally but do not sign")
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = time.monotonic() - t0
        frame = ex.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t * 1000)
        raw.append((t, frame))
        for ev in dec.push(t, frame):
            got.append(ev)
            print(f"  captured repetition {len(got)} (model thought: {ev.top3[0][0]} {ev.top3[0][1]:.0%})")
        view = cv2.flip(bgr, 1)
        msg = f"{args.word}: {len(got)}/{args.count}" if args.word != "_idle" else f"idle {t:.0f}/{args.seconds:.0f}s"
        cv2.putText(view, msg, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("record", view)
        done = (len(got) >= args.count) if args.word != "_idle" else (t >= args.seconds)
        if (cv2.waitKey(1) & 0xFF) == ord("q") or done:
            break
    cap.release()
    ex.close()
    cv2.destroyAllWindows()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    np.savez_compressed(os.path.join(args.save_clips, f"{args.word}_{stamp}.npz"),
                        times=np.array([t for t, _ in raw]), frames=np.stack([f for _, f in raw]))
    if args.word != "_idle" and got:
        prof = json.load(open(args.profile, encoding="utf-8")) if os.path.exists(args.profile) else {}
        prof.setdefault(args.word, []).extend([ev.embedding.round(6).tolist() for ev in got])
        json.dump(prof, open(args.profile, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"saved {len(got)} examples of '{args.word}' to {args.profile}")


if __name__ == "__main__":
    main()
