"""
Signer-independent splits. No signer ever appears in two splits.

BdSLW60's official protocol tests on signers U4 and U8 (Rubaiyeat et al., 2024),
so that is the default; numbers are then comparable with published results.

If file names carry no signer id, pseudo-signers are inferred by clustering
body proportions (shoulder width vs face size, arm length), which are stable
per person - better than a random split, but check the clusters.

  python scripts/make_splits.py --data bdslw60.npz --out splits.json \
      --test U4 U8 --val U2 U16
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live.data import ClipStore            # noqa: E402
from bdsl_live import contract as C             # noqa: E402


def body_signature(clip):
    p = np.abs(clip).sum(-1) > 0
    def d(a, b):
        m = p[:, a] & p[:, b]
        return np.median(np.linalg.norm(clip[m, a, :2] - clip[m, b, :2], axis=-1)) if m.any() else np.nan
    sw = d(C.S_LSH, C.S_RSH)
    feats = [d(C.S_CHEEK_A, C.S_CHEEK_B) / sw, d(C.S_FNOSE, C.S_CHIN) / sw,
             d(C.S_LSH, C.POSE_START + 3) / sw, d(C.S_RSH, C.POSE_START + 4) / sw,
             d(C.S_FOREHEAD, C.S_CHIN) / sw]
    return np.array(feats, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", nargs="*", default=["U4", "U8"])
    ap.add_argument("--val", nargs="*", default=None, help="default: 2 random training signers")
    ap.add_argument("--pseudo-signers", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    s = ClipStore(args.data)
    signers = s.signers.copy()
    if (signers == "UNKNOWN").mean() > 0.5:
        from sklearn.cluster import KMeans
        X = np.stack([body_signature(s.clip(i)) for i in range(len(s))])
        X = np.nan_to_num((X - np.nanmean(X, 0)) / (np.nanstd(X, 0) + 1e-6))
        km = KMeans(args.pseudo_signers, n_init=10, random_state=args.seed).fit(X)
        signers = np.array([f"P{k}" for k in km.labels_])
        print("WARNING: no signer ids in file names; using pseudo-signers from body proportions")
        args.test = args.test if set(args.test) & set(signers) else ["P0", "P1"]

    uniq = sorted(set(signers))
    test = [u for u in uniq if u in args.test]
    rest = [u for u in uniq if u not in test]
    rng = np.random.default_rng(args.seed)
    val = [u for u in (args.val or list(rng.choice(rest, size=min(2, len(rest) - 1), replace=False)))]
    train = [u for u in rest if u not in val]
    idx = {k: [int(i) for i in np.where(np.isin(signers, v))[0]] for k, v in
           (("train", train), ("val", val), ("test", test))}
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    json.dump({"signers": {"train": train, "val": val, "test": test}, "index": idx,
               "clip_signers": signers.tolist()}, open(args.out, "w"))
    for k in idx:
        print(f"{k:5s}: {len(idx[k]):6d} clips, signers {sorted(set(signers[idx[k]]))}")


if __name__ == "__main__":
    main()
