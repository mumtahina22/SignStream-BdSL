"""
In-graph featurizer: raw landmarks [B, T, L, 3] -> features [B, T, F].

It is part of the model and is exported with it, so the app only ever sends
raw landmarks. Every step below is a deliberate invariance:

  1. Body frame      centre = mid-shoulders, unit = shoulder width (averaged
                     over the window) -> invariant to where the signer stands
                     and how far from the camera they are. Falls back to the
                     face when shoulders are not visible.
  2. Dominant hand   the hand with more wrist motion is mapped to the "right"
                     slot by a proper mirror (x -> -x AND left/right slots
                     swapped) -> left-handed signers look like right-handed
                     ones, and a mirrored (selfie) camera is cancelled out.
  3. Roll            rotate so the shoulder line is horizontal -> tilted phone.
  4. Handshape       wrist-centred, palm-size-scaled hand coordinates plus
                     joint-angle cosines -> shape independent of position/size.
  5. Location        fingertip-to-face distances (nose/chin/forehead/mouth).
  6. Movement        velocities on the fixed FPS grid.
  7. Non-manual      mouth opening and eyebrow height.
Missing landmarks (all-zero rows) are masked everywhere.
"""
import torch
import torch.nn as nn

from . import contract as C

EPS = 1e-6


def _norm(v):
    return torch.sqrt((v * v).sum(-1) + EPS)


def _cos(a, b):
    return (a * b).sum(-1) / torch.sqrt(((a * a).sum(-1) + EPS) * ((b * b).sum(-1) + EPS))


def _wmean(x, w, dim):
    """weighted mean of x over dim with weights w (w broadcastable), safe when sum(w)=0."""
    return (x * w).sum(dim) / w.sum(dim).clamp(min=1.0)


ANGLE_TRIPLES = []
for f in C.FINGERS:
    for k in range(1, 4):
        ANGLE_TRIPLES.append((f[k - 1], f[k], f[k + 1]))
SPREAD_PAIRS = [((2, 3), (5, 6)), ((5, 6), (9, 10)), ((9, 10), (13, 14)), ((13, 14), (17, 18))]


class Featurizer(nn.Module):
    def __init__(self, canonical=True):
        super().__init__()
        self.canonical = canonical   # False = ablation: raw image coordinates
        self.register_buffer("perm", torch.tensor(C.MIRROR_PERM, dtype=torch.long), persistent=False)
        t = torch.tensor(ANGLE_TRIPLES, dtype=torch.long)
        self.register_buffer("ang_a", t[:, 0].clone(), persistent=False)
        self.register_buffer("ang_b", t[:, 1].clone(), persistent=False)
        self.register_buffer("ang_c", t[:, 2].clone(), persistent=False)
        s = torch.tensor([[a0, a1, b0, b1] for (a0, a1), (b0, b1) in SPREAD_PAIRS], dtype=torch.long)
        self.register_buffer("sp", s, persistent=False)
        self.register_buffer("key", torch.tensor(C.HAND_KEY, dtype=torch.long), persistent=False)
        self.register_buffer("palm", torch.tensor(C.PALM, dtype=torch.long), persistent=False)
        self.out_dim = self._dim()
        # feature standardisation (fitted on training data, stored in the model)
        self.register_buffer("mu", torch.zeros(self.out_dim))
        self.register_buffer("sd", torch.ones(self.out_dim))

    @staticmethod
    def _dim():
        L = C.NUM_LANDMARKS
        f1 = L * 2
        f2 = 2 * 21 * 3
        f3 = 2 * (15 + 4)
        f4 = 2 * 12 + 5
        f5 = 2 * len(C.HAND_KEY) * 2 + 2 * (15 + 4)
        return f1 + f2 + f3 + f4 + f5 + 4 + 3

    # ---- helpers -------------------------------------------------------
    def _ref(self, u, p):
        """centre (B,2), unit length (B,), direction vector (B,2) from shoulders, else face."""
        sh_ok = (p[:, :, C.S_LSH] * p[:, :, C.S_RSH]).unsqueeze(-1)            # B,T,1
        lsh, rsh = u[:, :, C.S_LSH], u[:, :, C.S_RSH]
        c_sh = _wmean((lsh + rsh) * 0.5, sh_ok, 1)
        w_sh = _wmean(_norm(lsh - rsh).unsqueeze(-1), sh_ok, 1).squeeze(-1)
        v_sh = _wmean(lsh - rsh, sh_ok, 1)
        f_ok = (p[:, :, C.S_CHEEK_A] * p[:, :, C.S_CHEEK_B] * p[:, :, C.S_FNOSE]).unsqueeze(-1)
        ca, cb, nose = u[:, :, C.S_CHEEK_A], u[:, :, C.S_CHEEK_B], u[:, :, C.S_FNOSE]
        fw = _norm(cb - ca).unsqueeze(-1)
        drop = torch.cat([torch.zeros_like(fw), fw * 1.6], -1)
        c_f = _wmean(nose + drop, f_ok, 1)
        w_f = _wmean(fw, f_ok, 1).squeeze(-1) * 2.8
        v_f = _wmean(cb - ca, f_ok, 1)
        has_sh = sh_ok.sum(1) > 0                                              # B,1
        has_f = f_ok.sum(1) > 0
        one = torch.ones_like(c_sh)
        centre = torch.where(has_sh, c_sh, torch.where(has_f, c_f, 0 * one))
        unit = torch.where(has_sh.squeeze(-1), w_sh, torch.where(has_f.squeeze(-1), w_f, one[:, 0]))
        vx = torch.cat([one[:, :1], 0 * one[:, :1]], -1)
        vec = torch.where(has_sh, v_sh, torch.where(has_f, v_f, vx))
        return centre, unit.clamp(min=1e-3), vec

    def _hand(self, u3, ph):
        """u3: B,T,21,3 canonical coords; ph: B,T hand presence.
        returns local coords (B,T,63), angles (B,T,19)."""
        wrist = u3[:, :, :1]
        palm = _norm(u3[:, :, C.MIDDLE_MCP] - u3[:, :, C.WRIST]).clamp(min=1e-3)
        loc = (u3 - wrist) / palm[..., None, None]
        a = loc.index_select(2, self.ang_a)
        b = loc.index_select(2, self.ang_b)
        c = loc.index_select(2, self.ang_c)
        ang = _cos(b - a, c - b)                                                # B,T,15
        v1 = loc.index_select(2, self.sp[:, 1]) - loc.index_select(2, self.sp[:, 0])
        v2 = loc.index_select(2, self.sp[:, 3]) - loc.index_select(2, self.sp[:, 2])
        spread = _cos(v1, v2)                                                   # B,T,4
        m = ph.unsqueeze(-1)
        loc = loc.flatten(2) * m
        angs = torch.cat([ang, spread], -1) * m
        return loc, angs

    # ---- main ----------------------------------------------------------
    def forward(self, lm):
        lm = lm.float()
        p = (lm.abs().sum(-1) > 0).float()                                     # B,T,L
        valid = (p.sum(-1) > 0).float()                                        # B,T
        xy, z = lm[..., :2], lm[..., 2:3]

        # 1. body frame (centre/unit are symmetric, so mirror-consistent)
        centre, unit, _ = self._ref(xy, p)
        if not self.canonical:
            centre, unit = centre * 0, unit * 0 + 1
        u = (xy - centre[:, None, None, :]) / unit[:, None, None, None]
        zc = z / unit[:, None, None, None]

        # 2. dominant hand -> right slot via proper mirror
        def energy(start):
            w = u[:, :, start]
            pw = p[:, :, start]
            mv = _norm(w[:, 1:] - w[:, :-1]) * pw[:, 1:] * pw[:, :-1]
            return mv.sum(1) + 0.02 * pw.sum(1)
        flip = (energy(C.LHAND_START) > energy(C.RHAND_START))                 # B
        if not self.canonical:
            flip = flip & False
        um = u.index_select(2, self.perm) * torch.tensor([-1.0, 1.0], device=lm.device)
        f4d = flip[:, None, None, None]
        u = torch.where(f4d, um, u)
        zc = torch.where(f4d, zc.index_select(2, self.perm), zc)
        p = torch.where(flip[:, None, None], p.index_select(2, self.perm), p)

        # 3. roll: shoulder line horizontal
        _, _, vec = self._ref(u, p)
        vn = vec / _norm(vec).unsqueeze(-1)
        if not self.canonical:
            vn = torch.cat([vn[:, :1] * 0 + 1, vn[:, 1:] * 0], -1)
        cs, sn = vn[:, 0][:, None, None], vn[:, 1][:, None, None]
        x = cs * u[..., 0] + sn * u[..., 1]
        y = -sn * u[..., 0] + cs * u[..., 1]
        u = torch.stack([x, y], -1) * p.unsqueeze(-1)
        zc = zc * p.unsqueeze(-1)

        # features
        f1 = u.flatten(2)                                                      # L*2
        hands = []
        for start in (C.RHAND_START, C.LHAND_START):                           # dominant first
            u3 = torch.cat([u[:, :, start:start + 21], zc[:, :, start:start + 21]], -1)
            hands.append((u3, p[:, :, start]))
        (dU, dP), (nU, nP) = hands
        dloc, dang = self._hand(dU, dP)
        nloc, nang = self._hand(nU, nP)

        refs = [C.S_FNOSE, C.S_CHIN, C.S_FOREHEAD, C.S_MOUTH]
        rel = []
        for hU, hP in hands:
            for k in (C.WRIST, C.THUMB_TIP, C.INDEX_TIP):
                for r in refs:
                    m = hP * p[:, :, r]
                    rel.append(_norm(hU[:, :, k, :2] - u[:, :, r]) * m)
        both = dP * nP
        palm_n = nU[:, :, :, :2].index_select(2, self.palm).mean(2)
        rel += [_norm(dU[:, :, 0, :2] - nU[:, :, 0, :2]) * both,
                _norm(dU[:, :, 8, :2] - nU[:, :, 8, :2]) * both,
                _norm(dU[:, :, 8, :2] - palm_n) * both]
        f4 = torch.cat([torch.stack(rel, -1), (nU[:, :, 0, :2] - dU[:, :, 0, :2]) * both.unsqueeze(-1)], -1)

        # 6. velocities on the fixed time grid
        def vel(x, m):
            d = (x[:, 1:] - x[:, :-1]) * (m[:, 1:] * m[:, :-1]).unsqueeze(-1)
            return torch.cat([torch.zeros_like(x[:, :1]), d], 1)
        vk = []
        for hU, hP in hands:
            vk.append(vel(hU[:, :, :, :2].index_select(2, self.key).flatten(2), hP))
        vk.append(vel(dang, dP))
        vk.append(vel(nang, nP))
        f5 = torch.cat(vk, -1)

        flags = torch.stack([dP, nP, p[:, :, C.S_FNOSE], p[:, :, C.S_LSH] * p[:, :, C.S_RSH]], -1)

        # 7. non-manual: mouth opening, eyebrow-eye distance (both sides)
        fw = _norm(u[:, :, C.S_CHEEK_B] - u[:, :, C.S_CHEEK_A]).clamp(min=1e-3)
        mouth = _norm(u[:, :, C.S_LIP_IN_TOP] - u[:, :, C.S_LIP_IN_BOT]) / fw
        browa = _norm(u[:, :, C.S_BROW_A] - u[:, :, C.S_EYE_A]) / fw
        browb = _norm(u[:, :, C.S_BROW_B] - u[:, :, C.S_EYE_B]) / fw
        fm = p[:, :, C.S_CHEEK_A] * p[:, :, C.S_CHEEK_B] * p[:, :, C.S_LIP_IN_TOP] * p[:, :, C.S_BROW_A]
        nm = torch.stack([mouth, browa, browb], -1) * fm.unsqueeze(-1)

        feat = torch.cat([f1, dloc, nloc, dang, nang, f4, f5, flags, nm], -1)
        feat = ((feat - self.mu) / self.sd).clamp(-8.0, 8.0)
        return feat * valid.unsqueeze(-1), valid
