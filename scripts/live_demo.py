"""
Desktop live demo / reference app (webcam -> words).

  python scripts/live_demo.py --export export/ --mp-models mp_models/ [--profile me.json]

Keys: q quit, c clear sentence.
The frame is NOT mirrored before MediaPipe (contract); only the preview is.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live.extractor import HolisticExtractor               # noqa: E402
from bdsl_live.decoder import LiveDecoder, Personalizer, DecoderConfig  # noqa: E402


def load_runtime(export_dir, profile=None):
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(export_dir, "signstream.onnx"), providers=["CPUExecutionProvider"])
    run = lambda x: sess.run(None, {"landmarks": x.astype(np.float32)})
    contract = json.load(open(os.path.join(export_dir, "contract.json"), encoding="utf-8"))
    P = json.load(open(os.path.join(export_dir, "prototypes.json"), encoding="utf-8"))
    pers = None
    if profile and os.path.exists(profile):
        pers = Personalizer(np.array(P["W"]), P["scale"], P["temperature"])
        prof = json.load(open(profile, encoding="utf-8"))
        for word, embs in prof.items():
            if word in contract["classes"]:
                for e in embs:
                    pers.add(contract["classes"].index(word), np.array(e))
        print(f"personal profile: {sum(len(v) for v in prof.values())} examples for {len(prof)} words")
    cfg = DecoderConfig(**contract["decoder"])
    return run, contract, cfg, pers


def open_extractor(mp_dir):
    return HolisticExtractor(os.path.join(mp_dir, "pose_landmarker_full.task"),
                             os.path.join(mp_dir, "hand_landmarker.task"),
                             os.path.join(mp_dir, "face_landmarker.task"))


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--mp-models", required=True)
    ap.add_argument("--profile", default="")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    run, contract, cfg, pers = load_runtime(args.export, args.profile)
    dec = LiveDecoder(run, contract["classes"], cfg, pers)
    ex = open_extractor(args.mp_models)
    cap = cv2.VideoCapture(args.camera)
    sentence, last, t0 = [], None, time.monotonic()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = time.monotonic() - t0
        frame = ex.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t * 1000)   # RGB, full res, unmirrored
        for ev in dec.push(t, frame):
            last = ev
            if ev.kind == "word":
                sentence.append(ev.label)
        view = cv2.flip(bgr, 1)                                              # preview only
        h, w = view.shape[:2]
        a = dec.last_activity
        cv2.rectangle(view, (10, h - 30), (10 + int(200 * a), h - 15), (0, 200, 0) if a > cfg.on else (120, 120, 120), -1)
        cv2.putText(view, "signing" if dec.state == "active" else "ready", (220, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(view, " ".join(sentence[-8:]), (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        if last is not None:
            txt = " | ".join(f"{c} {p:.0%}" for c, p in last.top3)
            col = (0, 255, 0) if last.kind == "word" else (0, 200, 255)
            cv2.putText(view, ("" if last.kind == "word" else "? ") + txt, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imshow("BdSL live", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            sentence, last = [], None
    cap.release()
    ex.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
