"""M1f: meaning as recollection (notes/plan_experiments.md, M1f).

Each agent's listener keeps a store of the episodes it understood: the message it heard and the object it was
about (the target, which it picked).  Entries fade with a half-life (`TrainCfg.recall_half_life`, in updates);
the store is the sums of the objects' one-hot features per word and per adjacent pair of words, and over
everything, so fading is one multiplication.

Hearing a message, the listener recalls, for each word and each adjacent pair (and a start key that is always
there, so silence is something too), what it brings back: per feature group (shape, each part, count) the
share of its remembered objects with each value, mixed with the share over everything remembered by a pseudo
count of one (a key never heard brings back the average).

Reading.  For each object and each key the network gets only comparisons, group by group:
    close    the recollection's share of the object's value
    lift     log(close / the same share over everything remembered)
    sharp    the recollection's largest share in the group (does what it brings back agree?)
and, per key, log(1 + number of remembered uses), whether it is the start, a word or a pair, and its position.
No input says which symbol was said, and none gives an object's raw features: no weight can belong to a word
or to a shape (tests check that relabelling symbols, or shapes, consistently in the store and on the map
changes nothing).  An attention block lets an object's keys see each other (so one key's evidence can be
weighed against another's); attention pooling gives the object's state; the score of an object comes from its
state and the mean over all objects, as in the other listeners.

`raw=True` (reader 'memory_raw', the control): each key also gets a learned vector for its symbols, and each
object its raw features.  Weights can then take meanings back.

The store is made of buffers, so it is saved with the agent; it changes only through `fade` and `remember`,
which training calls once per update after the PPO epochs (`version` counts the changes, and training checks
that the store did not change while the update's episodes were being learned from).
"""
import math
import torch
from torch import nn
from .agents import Block
from .world import NV, NPART, NCOUNT


class MemoryListener(nn.Module):
    def __init__(self, n_shapes, vocab, max_len, embedding=None, raw=False, d=64, heads=4):
        super().__init__()
        self.V, self.L, self.raw = vocab, max_len, raw
        sizes = [n_shapes] + [NV] * NPART + [NCOUNT]; self.G = len(sizes); F = sum(sizes); self.F = F
        self.slices = []; gm = torch.zeros(F, self.G); s = 0
        for g, n in enumerate(sizes): gm[s:s + n, g] = 1; self.slices.append((s, s + n)); s += n
        self.register_buffer('gm', gm, persistent=False)
        self.register_buffer('unif', gm @ (1 / torch.tensor(sizes, dtype=torch.float)), persistent=False)   # [F]
        # the store (persistent: saved with the agent)
        self.register_buffer('w_sum', torch.zeros(vocab, F)); self.register_buffer('w_cnt', torch.zeros(vocab))
        self.register_buffer('p_sum', torch.zeros(vocab * vocab, F)); self.register_buffer('p_cnt', torch.zeros(vocab * vocab))
        self.register_buffer('a_sum', torch.zeros(F)); self.register_buffer('a_cnt', torch.zeros(()))
        self.version = 0
        din = 3 * self.G + 4 + max_len
        self.inp = nn.Sequential(nn.Linear(din, d), nn.ReLU(), nn.Linear(d, d))
        self.block = Block(d, heads)
        self.pool_norm = nn.LayerNorm(d); self.pool_q = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.score = nn.Sequential(nn.Linear(2 * d, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        if raw:
            if embedding is None: raise ValueError('memory_raw needs the shared embedding')
            self.embedding = embedding                                   # shared with the agent's speaker
            self.sym = nn.Linear(2 * embedding.embedding_dim, d); self.objf = nn.Linear(F, d)

    # ------------------------------------------------------------------ the store
    @torch.no_grad()
    def fade(self, factor):
        for b in (self.w_sum, self.w_cnt, self.p_sum, self.p_cnt, self.a_sum, self.a_cnt): b.mul_(factor)
        self.version += 1

    @torch.no_grad()
    def remember(self, tok, feats):
        """tok [B, L] messages understood; feats [B, F] the objects they were about (one-hot per group)."""
        self.version += 1
        if len(tok) == 0: return
        V = self.V; feats = feats.float()
        alive = (tok != V).long().cumprod(1).bool()
        for t in range(tok.shape[1]):
            a = alive[:, t]
            if not a.any(): break
            x = tok[a, t]; f = feats[a]; one = torch.ones(len(x), device=f.device)
            self.w_sum.index_add_(0, x, f); self.w_cnt.index_add_(0, x, one)
            if t > 0:
                k = tok[a, t - 1] * V + x
                self.p_sum.index_add_(0, k, f); self.p_cnt.index_add_(0, k, one)
        self.a_sum += feats.sum(0); self.a_cnt += len(feats)

    def base(self):
        """[F] what everything remembered brings back (uniform when nothing is)."""
        return (self.a_sum + self.unif) / (self.a_cnt + 1)

    def keys(self, tok):
        """For messages tok [M, L'] (L' <= L): recollection R [M, K, F], key features [M, K, 4 + L], sharpness
        [M, K, G], mask [M, K], and the symbol pairs [M, K, 2] (for `raw`).  K = 2 L': the start, the words, the
        pairs (t >= 1)."""
        V = self.V; M, Lt = tok.shape; dev = tok.device
        alive = (tok != V).long().cumprod(1).bool()
        x = tok.clamp_max(V - 1)
        base = self.base()
        w = (self.w_sum[x] + base) / (self.w_cnt[x] + 1)[..., None]                          # [M, Lt, F]
        wc = self.w_cnt[x]
        pk = x[:, :-1] * V + x[:, 1:]
        p = (self.p_sum[pk] + base) / (self.p_cnt[pk] + 1)[..., None]                       # [M, Lt-1, F]
        pc = self.p_cnt[pk]
        R = torch.cat((base.expand(M, 1, -1), w, p), 1)
        cnt = torch.cat((torch.zeros(M, 1, device=dev), wc, pc), 1)
        mask = torch.cat((torch.ones(M, 1, dtype=torch.bool, device=dev), alive, alive[:, 1:]), 1)
        K = R.shape[1]
        kind = torch.zeros(M, K, 3, device=dev); kind[:, 0, 0] = 1; kind[:, 1:1 + Lt, 1] = 1; kind[:, 1 + Lt:, 2] = 1
        pos = torch.zeros(M, K, self.L, device=dev)
        t = torch.arange(Lt, device=dev)
        pos[:, 1:1 + Lt] = nn.functional.one_hot(t, self.L).float()[None]
        if Lt > 1: pos[:, 1 + Lt:] = nn.functional.one_hot(t[1:], self.L).float()[None]
        kf = torch.cat((torch.log1p(cnt)[..., None], kind, pos), -1)
        sharp = torch.stack([R[..., a:b].max(-1).values for a, b in self.slices], -1)
        start = torch.full((M, 1), V + 1, dtype=torch.long, device=dev)
        first = torch.cat((start, torch.full_like(tok, V + 1), tok[:, :-1]), 1)
        second = torch.cat((start, tok, tok[:, 1:]), 1)
        return R, kf, sharp, mask, torch.stack((first, second), -1)

    def compare(self, O, R):
        """O [..., n, F], R [..., K, F] (leading dimensions broadcast) -> close [..., n, K, G], lift [..., n, K, G]."""
        close = torch.stack([O[..., a:b] @ R[..., a:b].transpose(-1, -2) for a, b in self.slices], -1)
        bc = (O * self.base()) @ self.gm                                                     # [..., n, G]
        lift = torch.log(close + 1e-4) - torch.log(bc[..., None, :] + 1e-4)
        return close, lift

    def judge(self, O, R, kf, sharp, mask, sym=None):
        """O [..., n, F]; R [..., K, F]; kf [..., K, Dk]; sharp [..., K, G]; mask [..., K] -> logits [..., n], value [...]."""
        close, lift = self.compare(O, R)
        n = O.shape[-2]
        st = torch.cat((sharp, kf), -1)[..., None, :, :]
        z = torch.cat((close, lift, st.expand(*close.shape[:-1], st.shape[-1])), -1)
        h = self.inp(z)                                                                       # [..., n, K, d]
        if self.raw:
            h = h + self.sym(self.embedding(sym).flatten(-2))[..., None, :, :] + self.objf(O)[..., :, None, :]
        m = mask[..., None, :]                                                               # [..., 1, K]
        h = self.block(h, h, m)
        a = (self.pool_norm(h) @ self.pool_q) / math.sqrt(h.shape[-1])                      # [..., n, K]
        a = a.masked_fill(~m, float('-inf')).softmax(-1)
        h = self.norm((a[..., None] * h).sum(-2))                                            # [..., n, d]
        pooled = h.mean(-2)
        logits = self.score(torch.cat((h, pooled[..., None, :].expand_as(h)), -1)).squeeze(-1)
        return logits, self.value(pooled).squeeze(-1)

    def _trim(self, tok):
        """Drop the columns after the longest message (keys there are masked anyway)."""
        n = int((tok != self.V).long().cumprod(1).sum(1).max().item()) if len(tok) else 0
        return tok[:, :max(n, 1)]

    def forward(self, lis_in, tok):
        """logits [B, n], value [B]."""
        R, kf, sharp, mask, sym = self.keys(self._trim(tok))
        return self.judge(lis_in, R, kf, sharp, mask, sym if self.raw else None)

    @torch.no_grad()
    def logp_all(self, lis_in, tidx, cand, budget=6e7, half=False):
        """log P(target) for every episode x every candidate [e, M]: the same `judge`, broadcast."""
        e, n, _ = lis_in.shape; M = len(cand)
        R, kf, sharp, mask, sym = self.keys(self._trim(cand)); K = R.shape[1]
        d = self.inp[0].out_features; out = torch.empty(e, M, device=lis_in.device)
        step = max(1, int(budget // (M * n * K * d * 4)))
        for s in range(0, e, step):
            with torch.autocast(lis_in.device.type, dtype=torch.bfloat16, enabled=half):
                lg = self.judge(lis_in[s:s + step, None], R[None], kf[None], sharp[None], mask[None], sym[None] if self.raw else None)[0]
            out[s:s + step] = lg.float().log_softmax(-1).gather(2, tidx[s:s + step, None, None].expand(-1, M, 1)).squeeze(2)
        return out


class SlowStore(nn.Module):
    """M1h: a slow store of understood episodes, used only by the thinking speaker as an anchor (no network reads
    it).  The same sums as the memory listener's store, with a long half-life (`TrainCfg.anchor_half_life`), so it
    still holds what the adults' words were about long after they stop speaking.

    anchor(m, target): for each feature group (shape, each part, count), the largest lift any key of m (its words
    and adjacent pairs; no start key) gives the target's value, summed over the groups:
        lift_k,g = log(<f_g(t), R_k,g> + 1e-4) - log(<f_g(t), b_g> + 1e-4),     anchor = sum_g max_k lift_k,g
    It says whether the words, as they were long used, fit the target; telling the target from the other objects is
    the own listener's part of the thought.  A key never remembered brings back the average (lift 0), so an unheard
    pair neither helps nor hurts; the right noun lifts the shape and a wrong one does not; a part word with its value
    word lifts that part sharply where the value word alone is spread over three parts.  The max means one good key
    per group is enough and a redundant word adds nothing.
    (Offline checks, 10 Dec, on the drifted M1G no_prior agents with a store built from the adults' messages: this
    version brought the thought back to the adults' phrase on 0.74 of trained kinds (0 without); reading the store
    as a listener against the map, by the best key per group or by all keys, did worse (0.42, 0.50): a wrong noun
    hurts every object on the map alike, so it does not change the pick.)"""

    def __init__(self, n_shapes, vocab):
        super().__init__()
        self.V = vocab
        sizes = [n_shapes] + [NV] * NPART + [NCOUNT]; F = sum(sizes)
        gm = torch.zeros(F, len(sizes)); s = 0
        for g, n in enumerate(sizes): gm[s:s + n, g] = 1; s += n
        self.register_buffer('gm', gm, persistent=False)
        self.register_buffer('unif', gm @ (1 / torch.tensor(sizes, dtype=torch.float)), persistent=False)
        self.register_buffer('w_sum', torch.zeros(vocab, F)); self.register_buffer('w_cnt', torch.zeros(vocab))
        self.register_buffer('p_sum', torch.zeros(vocab * vocab, F)); self.register_buffer('p_cnt', torch.zeros(vocab * vocab))
        self.register_buffer('a_sum', torch.zeros(F)); self.register_buffer('a_cnt', torch.zeros(()))
        self.version = 0

    fade = MemoryListener.fade
    remember = MemoryListener.remember
    base = MemoryListener.base

    @torch.no_grad()
    def recall(self, tok):
        """tok [..., L] -> R [..., K, F] and mask [..., K] for the words and adjacent pairs (K = 2L - 1)."""
        V = self.V; alive = (tok != V).long().cumprod(-1).bool(); x = tok.clamp_max(V - 1); b = self.base()
        w = (self.w_sum[x] + b) / (self.w_cnt[x] + 1)[..., None]
        pk = x[..., :-1] * V + x[..., 1:]
        p = (self.p_sum[pk] + b) / (self.p_cnt[pk] + 1)[..., None]
        return torch.cat((w, p), -2), torch.cat((alive, alive[..., 1:]), -1)

    @torch.no_grad()
    def anchor(self, tok, tf, budget=2e7):
        """tok [M, L] (the same candidates for every episode) or [e, M, L] (each its own); tf [e, F] the targets'
        features (one-hot per group) -> [e, M]."""
        n_ = int((tok != self.V).long().cumprod(-1).sum(-1).max().item()) if tok.numel() else 0
        tok = tok[..., :max(n_, 1)]                                                          # keys after the longest message are masked anyway
        R, mask = self.recall(tok)                                                           # [(e,) M, K, F], [(e,) M, K]
        idx = torch.stack([tf[:, a:b].argmax(-1) + a for a, b in self.slices()], -1)         # [e, G] the target's feature per group
        bc = self.base()[idx]                                                                # [e, G]
        e, G = idx.shape; M, K = R.shape[-3], R.shape[-2]
        out = torch.empty(e, M, device=tok.device)
        step = max(1, int(budget // (M * K * G)))
        for s in range(0, e, step):
            ix = idx[s:s + step]; k = len(ix)
            if tok.dim() == 2: close = R[:, :, ix].permute(2, 0, 1, 3); mk = mask[None]          # [k, M, K, G]
            else: close = R[s:s + step].gather(-1, ix[:, None, None, :].expand(k, M, K, G)); mk = mask[s:s + step]
            lift = torch.log(close + 1e-4) - torch.log(bc[s:s + step, None, None, :] + 1e-4)
            lift = lift.masked_fill(~mk[..., None], float('-inf')).max(-2).values             # [k, M, G]
            out[s:s + step] = torch.where(torch.isfinite(lift), lift, torch.zeros_like(lift)).sum(-1)   # an empty message: 0
        return out

    def slices(self):
        cols = self.gm.argmax(1); G = self.gm.shape[1]
        return [(int((cols < g).sum()), int((cols <= g).sum())) for g in range(G)]
