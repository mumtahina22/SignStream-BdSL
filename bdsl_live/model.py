"""
SignStream model: featurizer -> conv/attention encoder -> three heads.

  activity  per-frame probability that a sign is in progress. Drives the live
            segmenter, so the app knows WHEN a word starts and ends instead of
            guessing from a fixed sliding window.
  class     activity-gated attention pooling -> cosine classifier over the
            signs + one "no sign" logit. Rejects idle hands, fidgeting and
            half-finished signs instead of forcing one of the words.
  embedding L2-normalised vector; the cosine classifier makes class weights
            and user examples live in the same space, so the app can add a
            user's own 3-5 examples per word as prototypes without retraining.

Plain ops only (Linear, depthwise Conv1d, LayerNorm, matmul/softmax): exports
cleanly to ONNX / TFLite / TorchScript, and it is ~1.5 M parameters.
No absolute positional encoding: the encoder is shift-equivariant in time, so
a sign placed anywhere inside the live window is treated the same.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .featurizer import Featurizer


class ConvBlock(nn.Module):
    def __init__(self, d, k=15, drop=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.ln2 = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, m):
        h = self.ln(x)
        a, g = self.pw1(h).chunk(2, -1)
        h = (a * torch.sigmoid(g)) * m                       # GLU, zero padded frames
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.ln2(h))
        return x + self.drop(self.pw2(h))


class AttnBlock(nn.Module):
    def __init__(self, d, heads=4, drop=0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, m):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        s = s + (1.0 - m.squeeze(-1))[:, None, None, :] * -1e4      # mask padded keys
        a = torch.softmax(s, -1)
        o = (a @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.out(o))
        return x + self.drop(self.ff(self.ln2(x)))


class SignStream(nn.Module):
    def __init__(self, num_classes, d=192, depth=3, emb=128, drop=0.1, scale=16.0, margin=0.2, canonical=True):
        super().__init__()
        self.num_classes = num_classes
        self.feat = Featurizer(canonical)
        self.inp = nn.Sequential(nn.Linear(self.feat.out_dim, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(drop))
        blocks = []
        for _ in range(depth):
            blocks += [ConvBlock(d, drop=drop), ConvBlock(d, drop=drop), AttnBlock(d, drop=drop)]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d)
        self.act_head = nn.Linear(d, 1)
        self.pool_score = nn.Linear(d, 1)
        self.emb = nn.Linear(d, emb)
        self.none_head = nn.Linear(d, 1)
        self.W = nn.Parameter(torch.randn(num_classes, emb) * 0.05)   # class directions
        self.scale, self.margin = scale, margin
        self.register_buffer("temperature", torch.ones(1))

    def encode(self, lm):
        x, valid = self.feat(lm)
        m = valid.unsqueeze(-1)
        h = self.inp(x) * m
        for b in self.blocks:
            h = b(h, m) * m
        h = self.norm(h)
        act_logit = self.act_head(h).squeeze(-1)                          # B,T
        # activity-gated attention pooling
        g = self.pool_score(h).squeeze(-1) + F.logsigmoid(act_logit)
        g = g + (1.0 - valid) * -1e4
        w = torch.softmax(g, 1).unsqueeze(-1)
        pooled = (w * h).sum(1)
        e = F.normalize(self.emb(pooled), dim=-1)
        return act_logit, pooled, e

    def logits(self, pooled, e, target=None):
        cos = e @ F.normalize(self.W, dim=-1).t()                         # B,C
        if target is not None and self.margin > 0:                        # CosFace margin (train only)
            is_sign = (target < self.num_classes)
            oh = F.one_hot(target.clamp(max=self.num_classes - 1), self.num_classes).float()
            cos = cos - self.margin * oh * is_sign.float().unsqueeze(-1)
        none = self.none_head(pooled)                                     # B,1
        return torch.cat([self.scale * cos, none], -1)                    # last index = "no sign"

    def forward(self, lm):
        """Inference graph (what gets exported).
        lm: [B, T, L, 3] raw landmarks. Returns probs [B, C+1] (last = no sign),
        activity [B, T] in 0..1, embedding [B, E]."""
        act_logit, pooled, e = self.encode(lm)
        z = self.logits(pooled, e) / self.temperature
        return torch.softmax(z, -1), torch.sigmoid(act_logit), e
