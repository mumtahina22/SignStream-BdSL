"""
Train SignStream with signer-independent model selection.

  python scripts/train.py --data bdslw60.npz --splits splits.json --out runs/v1

Selection uses held-out SIGNERS only (val split). The test signers are only
touched by evaluate() at the very end, once.
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bdsl_live.data import ClipStore, Composer, StreamDataset, collate, clip_batch, IGNORE  # noqa: E402
from bdsl_live.model import SignStream                                                       # noqa: E402


def fit_feature_stats(model, comp, n=1500, bs=64, seed=0):
    """Mean/std of every feature over valid frames of augmented training windows."""
    rng = np.random.default_rng(seed)
    s1 = s2 = cnt = 0
    for k in range(0, n, bs):
        batch = [comp.sample(comp.idx[rng.integers(len(comp.idx))], rng) for _ in range(bs)]
        lm, _, _ = collate(batch)
        with torch.no_grad():
            f, v = model.feat(lm)
        m = v.reshape(-1) > 0
        x = f.reshape(-1, f.shape[-1])[m].double()
        s1, s2, cnt = s1 + x.sum(0), s2 + (x * x).sum(0), cnt + len(x)
    mu = s1 / cnt
    sd = torch.sqrt((s2 / cnt - mu * mu).clamp(min=0)).clamp(min=1e-2)
    model.feat.mu.copy_(mu.float())
    model.feat.sd.copy_(sd.float())


def losses(model, lm, act, y, margin=True):
    act_logit, pooled, e = model.encode(lm)
    logits = model.logits(pooled, e, y if margin else None)
    l_cls = F.cross_entropy(logits, y, label_smoothing=0.1)
    m = act != IGNORE
    l_act = F.binary_cross_entropy_with_logits(act_logit[m], act[m]) if m.any() else logits.sum() * 0
    return l_cls, l_act, logits, act_logit


@torch.no_grad()
def evaluate(model, store, indices, comp=None, device="cpu", bs=64):
    """Isolated top-1/top-5 on plain clips + composed-window accuracy (incl. 'no sign')."""
    model.eval()
    nc = model.num_classes
    top1 = top5 = n = 0
    for k in range(0, len(indices), bs):
        lm, _, y = clip_batch(store, indices[k:k + bs])
        p, _, _ = model(lm.to(device))
        p = p[:, :nc].cpu()
        top = p.topk(5, -1).indices
        top1 += (top[:, 0] == y).sum().item()
        top5 += (top == y[:, None]).any(-1).sum().item()
        n += len(y)
    out = {"top1": top1 / n, "top5": top5 / n}
    if comp is not None:
        rng = np.random.default_rng(123)
        ok = tot = act_ok = act_n = 0
        for k in range(0, min(len(indices), 1200), bs):
            batch = [comp.sample(i, rng) for i in indices[k:k + bs]]
            lm, act, y = collate(batch)
            p, a, _ = model(lm.to(device))
            ok += (p.argmax(-1).cpu() == y).sum().item()
            tot += len(y)
            m = act != IGNORE
            act_ok += ((a.cpu()[m] > 0.5).float() == act[m]).sum().item()
            act_n += m.sum().item()
        out.update({"stream_acc": ok / tot, "activity_acc": act_ok / max(act_n, 1)})
    return out


def fit_temperature(model, comp, indices, device, n=1500, bs=64):
    rng = np.random.default_rng(7)
    L, Y = [], []
    model.eval()
    with torch.no_grad():
        for k in range(0, min(len(indices), n), bs):
            lm, _, y = collate([comp.sample(i, rng) for i in indices[k:k + bs]])
            _, pooled, e = model.encode(lm.to(device))
            L.append(model.logits(pooled, e).cpu())
            Y.append(y)
    L, Y = torch.cat(L), torch.cat(Y)
    logt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(L / logt.exp(), Y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logt.detach().exp().clamp(0.5, 5.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--epoch-size", type=int, default=0, help="windows per epoch (default: 2x train clips)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.15)
    ap.add_argument("--act-weight", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--init", default="", help="checkpoint to fine-tune from (e.g. BdSLW401 pretraining)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-canon", action="store_true", help="ablation: no body/hand canonicalisation")
    ap.add_argument("--no-ssc", action="store_true", help="ablation: no synthetic stream composition")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    store = ClipStore(args.data)
    sp = json.load(open(args.splits))
    tr, va = sp["index"]["train"], sp["index"]["val"]
    print("signers  train:", sp["signers"]["train"], " val:", sp["signers"]["val"], " test:", sp["signers"]["test"])
    comp_tr = Composer(store, tr, train=True, ssc=not args.no_ssc)
    comp_va = Composer(store, va, train=False)

    cfg = dict(num_classes=len(store.classes), d=args.d, depth=args.depth, drop=args.drop,
               canonical=not args.no_canon)
    model = SignStream(**cfg)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["model"]
        own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(sd, strict=False)
        print(f"initialised {len(sd)}/{len(own)} tensors from {args.init}")
    else:
        fit_feature_stats(model, comp_tr)
    model.to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M, features: {model.feat.out_dim}")

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    decay, step = 0.998, 0

    ds = StreamDataset(comp_tr, epoch_size=args.epoch_size or 2 * len(tr))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2 or n == "W"]
    dec = [p for n, p in model.named_parameters() if not (p.ndim < 2 or n == "W")]
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0}],
                            lr=args.lr)
    steps = args.epochs * len(dl)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best, bad, log = -1, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tl, ta, tn = time.time(), 0, 0, 0
        for lm, act, y in dl:
            lm, act, y = lm.to(dev), act.to(dev), y.to(dev)
            with torch.autocast(dev, enabled=use_amp):
                l_cls, l_act, logits, _ = losses(model, lm, act, y)
                loss = l_cls + args.act_weight * l_act
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            dk = min(decay, (1 + step) / (10 + step))   # EMA warm-up
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dk).add_(pm.detach(), alpha=1 - dk)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tl += loss.item() * len(y)
            ta += (logits.argmax(-1) == y).sum().item()
            tn += len(y)
        r = evaluate(ema, store, va, comp_va, dev)
        r.update(epoch=ep, loss=tl / tn, train_acc=ta / tn, sec=time.time() - t0)
        log.append(r)
        score = r["top1"] + 0.5 * r["stream_acc"]
        flag = ""
        if score > best:
            best, bad, flag = score, 0, " *"
            torch.save({"model": ema.state_dict(), "config": cfg, "classes": store.classes,
                        "val": r, "splits": sp["signers"]}, os.path.join(args.out, "best.pt"))
        else:
            bad += 1
        print(f"ep {ep:3d} loss {r['loss']:.3f} train {r['train_acc']:.3f} | val(unseen signers) "
              f"top1 {r['top1']:.3f} top5 {r['top5']:.3f} stream {r['stream_acc']:.3f} "
              f"activity {r['activity_acc']:.3f} | {r['sec']:.0f}s{flag}", flush=True)
        json.dump(log, open(os.path.join(args.out, "log.json"), "w"), indent=1)
        if bad >= args.patience:
            print("early stop")
            break

    ck = torch.load(os.path.join(args.out, "best.pt"), map_location="cpu")
    model = SignStream(**ck["config"])
    model.load_state_dict(ck["model"])
    model.to(dev)
    T = fit_temperature(model, comp_va, va, dev)
    model.temperature.fill_(T)
    ck["model"] = model.state_dict()
    torch.save(ck, os.path.join(args.out, "best.pt"))
    print(f"calibration temperature {T:.3f}; best val: {ck['val']}")


if __name__ == "__main__":
    main()
