"""Build a synthetic ClipStore + signer-wise splits for pipeline testing."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from bdsl_live.data import ClipStore
from tests.synthetic import build_store

out = sys.argv[1] if len(sys.argv) > 1 else "synthetic"
os.makedirs(out, exist_ok=True)
clips, labels, sids, cids, names, signers, classes = build_store()
ClipStore.save(os.path.join(out, "synthetic.npz"), clips, labels, sids, cids, names)
sids = np.array(sids)
split = {"train": [f"S{k:02d}" for k in range(10)], "val": ["S10", "S11"], "test": ["S12", "S13"]}
idx = {k: [int(i) for i in np.where(np.isin(sids, v))[0]] for k, v in split.items()}
json.dump({"signers": split, "index": idx, "clip_signers": sids.tolist()}, open(os.path.join(out, "splits.json"), "w"))
print({k: len(v) for k, v in idx.items()}, "clips; test signers: S12 = left-handed, S13 = portrait camera")
