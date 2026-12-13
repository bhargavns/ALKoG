"""E6B, 11 Dec: empathy and imitation for emergence (notes/progress.md, "E6B").

E5M showed agents that understand each other while each speaks its own phrases: a speaker judged a thought with its
own listener, which understands every dialect and is almost never shown wrong.  Two additions, both cheap:

Partner model.  Each agent keeps a model of "a partner": a listener of the same kind, created as an exact copy of
its own listener (store and weights) when the agent becomes an adult ("the other is like me").  From then on it is
corrected only by what partners do:
    as a listener, the agent remembers what partners said and meant (the same evidence as its own store), and
    as a speaker, it sees which object the partner picked and remembers the phrase with THAT object (right or
        wrong), and its weights learn to predict the partner's pick (cross-entropy).
A thought is then judged by the partner model on the partner's own view (the objects in front of the partner),
in place of the own listener: "would someone like me, as experience has corrected, get this from where they are?"

Familiarity.  Each agent tallies, per kind of object, how often it heard each phrase for it (from episodes it
understood as a listener).  Phrases are hashed into `buckets` per kind (collisions are rare: a kind has few
phrases).  Counts fade with a half-life.  A thought ranks the tree's phrases by its own speaker's log P plus
w * log(1 + count) and adds the same term to the score: say it the way you heard it said.  A kind nobody has
named yet has no counts, so the thought falls back on composing from the phrase memory.

Nothing here reads which symbol means what; both pieces only count and copy.
"""
import copy
import torch
from torch import nn


class Familiarity:
    def __init__(self, n_kinds, vocab, device, half_life=500, buckets=2048):
        self.V, self.B, self.dev = vocab, buckets, device
        self.count = torch.zeros(n_kinds, buckets, device=device)
        self.decay = 0.5 ** (1 / half_life)

    def reset(self):
        self.count.zero_()

    def key(self, tok):
        """tok [..., L] -> bucket [...]: a hash of the symbols before the first STOP (the rest is ignored)."""
        V = self.V
        alive = (tok != V).long().cumprod(-1).bool()
        t = torch.where(alive, tok, torch.full_like(tok, V)).long()
        w = (V + 2) ** torch.arange(tok.shape[-1], device=tok.device, dtype=torch.long)
        s = ((t + 1) * w).sum(-1) % 2147483647                          # non-negative: (V+2)^L stays far below 2^63
        return (s * 40503) % self.B

    @torch.no_grad()
    def hear(self, tok, kinds, ok):
        """Call once per update.  tok [b, L] heard; kinds [b] what each was about; ok [b] understood."""
        self.count.mul_(self.decay)
        if ok.any():
            k = kinds[ok]; h = self.key(tok[ok])
            self.count.view(-1).index_add_(0, k * self.B + h, torch.ones(len(k), device=self.dev))

    def score(self, kinds, tok):
        """log(1 + count).  kinds [e]; tok [M, L] (shared candidates) or [e, M, L] -> [e, M]."""
        rows = self.count[kinds]                                         # [e, B]
        h = self.key(tok)
        if h.dim() == 1: return rows[:, h].log1p()
        return rows.gather(1, h).log1p()


class Partner:
    """The model of a partner: a copy of the agent's own listener, corrected by partners' actions."""
    def __init__(self, listener, lr):
        self.net = copy.deepcopy(listener)
        for p in self.net.parameters(): p.requires_grad_(True)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def __call__(self, lis_in, tok):
        return self.net(lis_in, tok)

    @torch.no_grad()
    def fade(self, factor): self.net.fade(factor)

    @torch.no_grad()
    def remember(self, tok, feats): self.net.remember(tok, feats)

    def learn(self, lis_in, tok, picked, n=512):
        """One step: predict the object the partner picked.  Returns the loss."""
        if len(tok) == 0: return 0.0
        if len(tok) > n:
            ix = torch.randperm(len(tok), device=tok.device)[:n]; lis_in, tok, picked = lis_in[ix], tok[ix], picked[ix]
        logits = self.net(lis_in, tok)[0]
        loss = nn.functional.cross_entropy(logits, picked)
        self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 0.5); self.opt.step()
        return loss.item()
