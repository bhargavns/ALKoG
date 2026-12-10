"""Speaker and listener for the pick game.  Sizes come from the world at run time.

Nothing here is shaped like the grammar: the speaker is one recurrent decoder over the whole vocabulary; the
listener reads the message with one recurrent encoder and scores each object with the same small network
(plus a summary of all objects, so it can compare them).  No slots per part, no attention over words.

M1e adds two other readers (`WorldCfg.reader`; 'last' is the listener above):
  attention  every object looks at the words through attention (`AttentionListener`).  No slots either; nothing
             says a word must count on its own.
  pair_sum   the hand-built reference: the objects are judged at each word from that word and the one before it,
             and the judgements are summed (`PairListener`).  Built so that nothing has to be carried.
"""
import math
import torch
from torch import nn
from torch.distributions import Categorical


def mlp(i, h, o): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.ReLU())


class Speaker(nn.Module):
    """What it knows (the target; for relations the landmark; the request type; the other objects if the world
    lets it see the map) -> up to max_len symbols, then STOP (= vocab).  BOS = vocab + 1."""

    def __init__(self, spk_dim, feat, vocab, max_len, hid=128, emb=32):
        super().__init__()
        self.vocab, self.max_len, self.feat = vocab, max_len, feat
        self.know = mlp(spk_dim, hid, hid)
        self.other = mlp(feat + spk_dim, 64, 64)
        self.join = mlp(hid + 64, hid, hid)
        self.embedding = nn.Embedding(vocab + 2, emb)
        self.cell = nn.GRUCell(emb + hid, hid)
        self.out = nn.Linear(hid, vocab + 1)
        self.value = nn.Linear(hid, 1)

    def see(self, spk_in, map_feats, map_mask):
        n = map_feats.shape[1]
        e = self.other(torch.cat((map_feats, spk_in[:, None].expand(-1, n, -1)), -1)) * map_mask[..., None].float()
        return self.join(torch.cat((self.know(spk_in), e.sum(1)), -1))

    def forward(self, ctx, forced=None, greedy=False):
        """tokens [B, max_len], log-probability, entropy, length."""
        B, dev = len(ctx), ctx.device
        h = ctx; prev = torch.full((B,), self.vocab + 1, device=dev, dtype=torch.long)
        alive = torch.ones(B, device=dev); logp = torch.zeros(B, device=dev); ent = torch.zeros(B, device=dev)
        length = torch.zeros(B, device=dev); toks = []
        for t in range(self.max_len):
            h = self.cell(torch.cat((self.embedding(prev), ctx), -1), h)
            dist = Categorical(logits=self.out(h))
            tok = forced[:, t] if forced is not None else (dist.logits.argmax(-1) if greedy else dist.sample())
            tok = torch.where(alive.bool(), tok, torch.full_like(tok, self.vocab))
            logp = logp + alive * dist.log_prob(tok); ent = ent + alive * dist.entropy()
            alive = alive * (tok != self.vocab).float(); length = length + alive
            toks.append(tok); prev = tok
        return torch.stack(toks, 1), logp, ent, length


class Listener(nn.Module):
    """A message and n objects -> a score per object."""

    def __init__(self, lis_dim, embedding, vocab, hid=128, width=64):
        super().__init__()
        self.vocab = vocab
        self.embedding = embedding                                   # shared with the agent's speaker
        self.gru = nn.GRU(embedding.embedding_dim, width, batch_first=True)
        self.obj = mlp(lis_dim + width, hid, hid)
        self.score = nn.Sequential(nn.Linear(2 * hid + width, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.value = nn.Sequential(nn.Linear(hid + width, 64), nn.Tanh(), nn.Linear(64, 1))

    def hear(self, tok):
        length = (tok != self.vocab).long().cumprod(1).sum(1)
        out, _ = self.gru(self.embedding(tok))
        last = out[torch.arange(len(tok), device=tok.device), (length - 1).clamp_min(0)]
        return last * (length > 0).float()[:, None]

    def forward(self, lis_in, tok):
        """logits [B, n], value [B]."""
        m = self.hear(tok); n = lis_in.shape[1]
        h = self.obj(torch.cat((lis_in, m[:, None].expand(-1, n, -1)), -1))
        pooled = h.mean(1)
        logits = self.score(torch.cat((h, pooled[:, None].expand(-1, n, -1), m[:, None].expand(-1, n, -1)), -1)).squeeze(-1)
        return logits, self.value(torch.cat((pooled, m), -1)).squeeze(-1)


class Attend(nn.Module):
    """Multi-head attention from x [..., n, d] to mem [..., T, d] (mask [..., T], True = there).  The leading
    dimensions broadcast, so the same code scores one message per map or every candidate on every map."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x, mem, mask):
        split = lambda t: t.unflatten(-1, (self.h, -1)).transpose(-2, -3)            # [..., h, len, d/h]
        q, k, v = split(self.q(x)), split(self.k(mem)), split(self.v(mem))
        att = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])                       # [..., h, n, T]
        att = att.masked_fill(~mask[..., None, None, :], float('-inf')).softmax(-1)
        return self.o((att @ v).transpose(-2, -3).flatten(-2))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.att = nn.LayerNorm(d), nn.LayerNorm(d), Attend(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, x, mem, mask):
        x = x + self.att(self.n1(x), mem, mask)
        return x + self.ff(self.n2(x))


class AttentionListener(nn.Module):
    """A message and n objects -> a score per object.  The words (after a start symbol, so that silence is
    something too) get a position and one round of attention among themselves; then every object looks at the
    words twice; the score of an object comes from what it then holds and the mean over all objects."""

    def __init__(self, lis_dim, embedding, vocab, max_len, d=64, heads=4, layers=2):
        super().__init__()
        self.vocab = vocab
        self.embedding = embedding                                   # shared with the agent's speaker
        self.word = nn.Linear(embedding.embedding_dim, d)
        self.pos = nn.Parameter(torch.zeros(max_len + 1, d)); nn.init.normal_(self.pos, std=0.02)
        self.among = Block(d, heads)
        self.obj = nn.Sequential(nn.Linear(lis_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.look = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.score = nn.Sequential(nn.Linear(2 * d, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))

    def hear(self, tok):
        """words [M, L + 1, d], mask [M, L + 1]."""
        bos = torch.full_like(tok[:, :1], self.vocab + 1)
        mask = torch.cat((torch.ones_like(bos, dtype=torch.bool), (tok != self.vocab).long().cumprod(1).bool()), 1)
        w = self.word(self.embedding(torch.cat((bos, tok), 1))) + self.pos[:tok.shape[1] + 1]
        return self.among(w, w, mask), mask

    def judge(self, lis_in, w, mask):
        """lis_in [..., n, D]; w [..., T, d]; mask [..., T] (leading dimensions broadcast) -> logits [..., n], value [...]."""
        h = self.obj(lis_in)
        for blk in self.look: h = blk(h, w, mask)
        h = self.norm(h); pooled = h.mean(-2)
        logits = self.score(torch.cat((h, pooled[..., None, :].expand_as(h)), -1)).squeeze(-1)
        return logits, self.value(pooled).squeeze(-1)

    def forward(self, lis_in, tok):
        """logits [B, n], value [B]."""
        w, mask = self.hear(tok)
        return self.judge(lis_in, w, mask)

    @torch.no_grad()
    def logp_all(self, lis_in, tidx, cand, budget=6e7, half=False):
        """log P(target) for every episode x every candidate [e, M]: the same `judge`, broadcast."""
        e, n, _ = lis_in.shape; M = len(cand); w, mask = self.hear(cand)
        d = w.shape[-1]; out = torch.empty(e, M, device=lis_in.device)
        step = max(1, int(budget // (M * n * d * 6)))
        for s in range(0, e, step):
            with torch.autocast(lis_in.device.type, dtype=torch.bfloat16, enabled=half):
                lg = self.judge(lis_in[s:s + step, None], w[None], mask[None])[0]                     # [k, M, n]
            out[s:s + step] = lg.float().log_softmax(-1).gather(2, tidx[s:s + step, None, None].expand(-1, M, 1)).squeeze(2)
        return out


class PairListener(Listener):
    """The hand-built reference reader.  The state at each word comes from that word and the one before it (the
    start symbol before the first); the objects are scored from each state as in `Listener`, and the scores are
    summed over the words.  Silence gives equal scores."""

    def __init__(self, lis_dim, embedding, vocab, hid=128, width=64):
        super().__init__(lis_dim, embedding, vocab, hid, width)
        del self.gru
        self.pair = mlp(2 * embedding.embedding_dim, width, width)

    def hear(self, tok):
        """state [M, L, width], alive [M, L]."""
        prev = torch.cat((torch.full_like(tok[:, :1], self.vocab + 1), tok[:, :-1]), 1)
        return self.pair(torch.cat((self.embedding(prev), self.embedding(tok)), -1)), (tok != self.vocab).long().cumprod(1).bool()

    def forward(self, lis_in, tok):
        m, alive = self.hear(tok); B, L, W = m.shape; n = lis_in.shape[1]; a = alive.float()
        x = lis_in[:, None].expand(-1, L, -1, -1)
        h = self.obj(torch.cat((x, m[:, :, None].expand(-1, -1, n, -1)), -1))                         # [B, L, n, hid]
        pooled = h.mean(2)
        lg = self.score(torch.cat((h, pooled[:, :, None].expand(-1, -1, n, -1), m[:, :, None].expand(-1, -1, n, -1)), -1)).squeeze(-1)
        length = a.sum(1, keepdim=True).clamp_min(1)
        v = self.value(torch.cat(((pooled * a[..., None]).sum(1) / length, (m * a[..., None]).sum(1) / length), -1)).squeeze(-1)
        return (lg * a[..., None]).sum(1), v

    @torch.no_grad()
    def logp_all(self, lis_in, tidx, cand, budget=6e7, half=False):
        """log P(target) for every episode x every candidate [e, M].  A state depends only on a pair of symbols, so
        the objects are scored once per distinct pair and the candidates add those scores up."""
        e, n, _ = lis_in.shape; M, L = cand.shape; V = self.vocab
        prev = torch.cat((torch.full_like(cand[:, :1], V + 1), cand[:, :-1]), 1)
        alive = (cand != V).long().cumprod(1).bool()
        key = (prev * (V + 2) + cand)[alive]
        uniq, inv = key.unique(return_inverse=True); U = len(uniq)
        if U == 0: return torch.full((e, M), -math.log(n), device=lis_in.device)
        pairs = torch.stack((uniq // (V + 2), uniq % (V + 2)), 1)                                     # [U, 2]: (previous, symbol)
        ones = torch.zeros(M, L, dtype=torch.long, device=cand.device); ones[alive] = inv + 1         # 0 = no word here
        out = torch.empty(e, M, device=lis_in.device)
        H = self.obj[0].out_features; step = max(1, int(budget // (max(U, M) * n * H)))
        m = self.pair(torch.cat((self.embedding(pairs[:, 0]), self.embedding(pairs[:, 1])), -1))      # [U, width]
        for s in range(0, e, step):
            x = lis_in[s:s + step]; k = len(x)
            h = self.obj(torch.cat((x[:, None].expand(-1, U, -1, -1), m[None, :, None].expand(k, -1, n, -1)), -1))
            pooled = h.mean(2)
            lg = self.score(torch.cat((h, pooled[:, :, None].expand(-1, -1, n, -1), m[None, :, None].expand(k, -1, n, -1)), -1)).squeeze(-1)
            lg = torch.cat((torch.zeros(k, 1, n, device=lg.device), lg), 1)                           # [k, U + 1, n]
            tot = torch.zeros(k, M, n, device=lg.device)
            for t in range(L): tot += lg[:, ones[:, t]]
            out[s:s + k] = tot.log_softmax(-1).gather(2, tidx[s:s + k, None, None].expand(-1, M, 1)).squeeze(2)
        return out


READERS = ('last', 'attention', 'pair_sum', 'memory', 'memory_raw')     # memory readers: recall.py (M1f)


class Agent(nn.Module):
    """Speaks and listens; a symbol is the same vector either way."""

    def __init__(self, world):
        super().__init__()
        cfg = world.cfg
        self.speaker = Speaker(world.spk_dim, world.F, cfg.n_vocab(), cfg.max_len)
        reader = getattr(cfg, 'reader', 'last')
        if reader == 'attention': self.listener = AttentionListener(world.lis_dim, self.speaker.embedding, cfg.n_vocab(), cfg.max_len)
        elif reader == 'pair_sum': self.listener = PairListener(world.lis_dim, self.speaker.embedding, cfg.n_vocab())
        elif reader in ('memory', 'memory_raw'):
            from .recall import MemoryListener
            self.listener = MemoryListener(cfg.n_shapes, cfg.n_vocab(), cfg.max_len, self.speaker.embedding if reader == 'memory_raw' else None,
                                           raw=reader == 'memory_raw')
        else: self.listener = Listener(world.lis_dim, self.speaker.embedding, cfg.n_vocab())

    def speak(self, ep, idx=None, forced=None, greedy=False):
        """tokens, log-prob, entropy, length, value for the episodes idx of a batch (all if None)."""
        s = (lambda x: x) if idx is None else (lambda x: x[idx])
        ctx = self.speaker.see(s(ep['spk_in']), s(ep['map_feats']), s(ep['map_mask']))
        tok, lp, ent, ln = self.speaker(ctx, forced=forced, greedy=greedy)
        return tok, lp, ent, ln, self.speaker.value(ctx).squeeze(-1)
