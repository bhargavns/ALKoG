"""Keeper and forager for the objects world.  The message encoder (Ears) and word decoder (Mouth)
are the watchtower ones: 16 symbols, up to 8 per utterance, then STOP.  The keeper's channel can be
made smaller (fewer symbols, shorter utterances) without changing any tensor shape."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical
from .env import NCH, SIZE, NACT, VIEW
from foraging.watchtower.agents import Ears, Mouth, VOCAB, MAX_LEN, STOP

TARGET_VEC = 15                                    # the named parts, one-hot, and which parts are named
FORAGER_VEC = NCH * VIEW * VIEW + 2 * SIZE + 1     # view, position, time
CELL = 32                                          # features per cell of the view


class SmallMouth(Mouth):
    """The watchtower word decoder restricted to symbols 0..vocab-1 and at most max_len symbols, then
    STOP.  Messages keep their [n, MAX_LEN] shape (padded with STOP).  With the full channel it is the
    watchtower decoder exactly."""
    def __init__(self, core=128, vocab=VOCAB, max_len=MAX_LEN):
        super().__init__(core)
        self.vocab, self.max_len = vocab, max_len

    def forward(self, h_core, forced=None, greedy=False):
        if self.vocab == VOCAB and self.max_len == MAX_LEN: return super().forward(h_core, forced, greedy)
        ctx = self.start(h_core); h = ctx; n = len(h_core); dev = h_core.device
        prev = torch.full((n,), VOCAB + 1, device=dev, dtype=torch.long)
        alive = torch.ones(n, device=dev); logp = torch.zeros(n, device=dev); ent = torch.zeros(n, device=dev)
        length = torch.zeros(n, device=dev); toks = []
        allowed = torch.zeros(VOCAB + 1, dtype=torch.bool, device=dev); allowed[:self.vocab] = True; allowed[STOP] = True
        only_stop = torch.zeros_like(allowed); only_stop[STOP] = True
        for t in range(MAX_LEN):
            h = self.cell(torch.cat((self.embedding(prev), ctx), -1), h)
            mask = allowed if t < self.max_len else only_stop
            dist = Categorical(logits=self.out(h).masked_fill(~mask, -1e9))
            if forced is not None: tok = forced[:, t]
            elif greedy: tok = dist.logits.argmax(-1)
            else: tok = dist.sample()
            tok = torch.where(alive.bool(), tok, torch.full_like(tok, STOP))
            logp = logp + alive * dist.log_prob(tok); ent = ent + alive * dist.entropy()
            alive = alive * (tok != STOP).float(); length = length + alive
            toks.append(tok); prev = tok
        return torch.stack(toks, 1), logp, ent, length


class Keeper(nn.Module):
    """Knows the needed object's three parts; speaks once; never moves."""
    def __init__(self, core=128, vocab=VOCAB, max_len=MAX_LEN):
        super().__init__()
        self.see = nn.Sequential(nn.Linear(TARGET_VEC, core), nn.ReLU(), nn.Linear(core, core), nn.ReLU())
        self.mouth = SmallMouth(core, vocab, max_len)
        self.vocab, self.max_len = vocab, max_len
        self.value = nn.Sequential(nn.Linear(core, 64), nn.Tanh(), nn.Linear(64, 1))
        self.core = core


class Forager(nn.Module):
    """Sees 5 x 5 around itself; hears the keeper once; remembers; moves and picks up.

    What it heard steers how it sees (FiLM): each cell of the view is encoded on its own, then scaled
    and shifted by amounts computed from the message, before the view is summarised.  The forager can
    so look for what it was told about.  Nothing here knows that messages or objects have parts.
    """
    def __init__(self, core=128):
        super().__init__()
        self.cell = nn.Conv2d(NCH, CELL, 1)
        self.film = nn.Linear(64, 2 * CELL)
        self.see = nn.Sequential(nn.Linear(CELL * VIEW * VIEW + 2 * SIZE + 1, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.ears = Ears()
        self.memory = nn.GRUCell(64 + 64 + 1, core)
        self.policy = nn.Linear(core, NACT)
        self.value = nn.Sequential(nn.Linear(core + TARGET_VEC, 64), nn.Tanh(), nn.Linear(64, 1))   # critic also sees the target
        self.core = core

    def encode(self, vec, heard_emb):
        n = NCH * VIEW * VIEW
        f = F.relu(self.cell(vec[:, :n].view(-1, NCH, VIEW, VIEW)))
        scale, shift = self.film(heard_emb).chunk(2, -1)
        f = F.relu(f * (1 + scale[:, :, None, None]) + shift[:, :, None, None])
        return self.see(torch.cat((f.flatten(1), vec[:, n:]), -1))

    def step(self, h, vec, heard_emb, fresh):
        return self.memory(torch.cat((self.encode(vec, heard_emb), heard_emb, fresh[:, None]), -1), h)
