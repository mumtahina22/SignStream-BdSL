"""
Export the trained model for apps, with parity checks on REAL windows.

Outputs in --out:
  signstream.onnx         ONNX (dynamic number of frames) for ONNX Runtime
                          Android / iOS / Web (onnxruntime-web) / desktop
  signstream_ts.pt        TorchScript, if you keep a PyTorch-Mobile app
  contract.json           landmark layout, FPS, window, classes, thresholds
  prototypes.json         class directions + scale/temperature (personalisation)

The featurizer is inside the graph: the app sends raw landmarks only.

  python scripts/export.py --ckpt runs/v1/best.pt --data bdslw60.npz --splits splits.json --out export/
"""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live import contract as C                       # noqa: E402
from bdsl_live.data import ClipStore, Composer            # noqa: E402
from bdsl_live.decoder import DecoderConfig               # noqa: E402
from bdsl_live.model import SignStream                    # noqa: E402


def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = SignStream(**ck["config"])
    m.load_state_dict(ck["model"])
    return m.eval(), ck


def export_onnx(model, path):
    x = torch.zeros(1, 32, C.NUM_LANDMARKS, 3)
    kw = dict(input_names=["landmarks"], output_names=["probs", "activity", "embedding"],
              opset_version=17)
    try:
        torch.onnx.export(model, (x,), path, dynamo=False,
                          dynamic_axes={"landmarks": {1: "frames"}, "activity": {1: "frames"}}, **kw)
    except TypeError:
        torch.onnx.export(model, (x,), path,
                          dynamic_axes={"landmarks": {1: "frames"}, "activity": {1: "frames"}}, **kw)


def real_windows(store, idx, n=40):
    comp = Composer(store, idx, train=False)
    rng = np.random.default_rng(0)
    return [comp.sample(idx[rng.integers(len(idx))], rng)[0] for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, ck = load(args.ckpt)
    store = ClipStore(args.data)
    val = json.load(open(args.splits))["index"]["val"]
    wins = real_windows(store, val)

    onnx_path = os.path.join(args.out, "signstream.onnx")
    export_onnx(model, onnx_path)
    ts = torch.jit.trace(model, (torch.from_numpy(wins[0][None]),), check_trace=False)
    ts_path = os.path.join(args.out, "signstream_ts.pt")
    ts.save(ts_path)

    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    worst = {"onnx": 0.0, "torchscript": 0.0}
    agree = {"onnx": 0, "torchscript": 0}
    with torch.no_grad():
        for w in wins:                                   # windows of different lengths
            x = torch.from_numpy(w[None])
            ref = [t.numpy() for t in model(x)]
            o = sess.run(None, {"landmarks": w[None]})
            s = [t.numpy() for t in ts(x)]
            for name, got in (("onnx", o), ("torchscript", s)):
                worst[name] = max(worst[name], max(float(np.abs(a - b).max()) for a, b in zip(ref, got)))
                agree[name] += int(ref[0].argmax() == got[0].argmax())
    print(f"parity on {len(wins)} real windows ({min(map(len, wins))}-{max(map(len, wins))} frames):")
    for k in worst:
        print(f"  {k:12s} max |diff| {worst[k]:.2e}, same top-1 {agree[k]}/{len(wins)}")
    assert worst["onnx"] < 1e-3 and agree["onnx"] == len(wins), "ONNX parity failed"

    cfg = dataclasses.asdict(DecoderConfig())
    with open(os.path.join(args.out, "contract.json"), "w", encoding="utf-8") as f:
        f.write(C.to_json(ck["classes"], {
            "no_sign_index": len(ck["classes"]),
            "outputs": {"probs": "[1, C+1] calibrated, last = no sign",
                        "activity": "[1, T] probability a sign is in progress",
                        "embedding": "[1, E] L2-normalised"},
            "decoder": cfg, "temperature": float(model.temperature),
            "val_unseen_signers": ck.get("val"), "splits": ck.get("splits")}))
    W = torch.nn.functional.normalize(model.W.detach(), dim=-1).numpy()
    json.dump({"classes": ck["classes"], "W": W.round(6).tolist(), "scale": model.scale,
               "temperature": float(model.temperature)},
              open(os.path.join(args.out, "prototypes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for p in (onnx_path, ts_path):
        print(f"  {os.path.basename(p):18s} {os.path.getsize(p) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
