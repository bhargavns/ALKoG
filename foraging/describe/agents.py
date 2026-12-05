"""Keeper and forager for the describe world.

The keeper reads the target and the other objects on the map as an unordered set: each object is encoded
by the same small network, together with the target, and the encodings are summed.  Nothing tells it which
parts matter.  The forager is the objects (E2) FiLM forager with the larger view.  Messages use the
watchtower word decoder and encoder: 16 symbols, up to 8, then STOP.
"""
import torch
from torch import nn
import torch.nn.functional as F
from foraging.objects.agents import SmallMouth
from foraging.watchtower.agents import Ears, VOCAB, MAX_LEN, STOP
from .env import NCH, SIZE, NACT, VIEW, FEAT, N_OBJ, KEEPER_VEC

CELL = 32


class Keeper(nn.Module):
    """Knows the target's parts and sees every other object on the map (parts only, no positions)."""
    def __init__(self, core=128, vocab=VOCAB, max_len=MAX_LEN):
        super().__init__()
        self.target = nn.Sequential(nn.Linear(FEAT, 64), nn.ReLU())
        self.other = nn.Sequential(nn.Linear(2 * FEAT, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.join = nn.Sequential(nn.Linear(128, core), nn.ReLU(), nn.Linear(core, core), nn.ReLU())
        self.mouth = SmallMouth(core, vocab, max_len)
        self.value = nn.Sequential(nn.Linear(core, 64), nn.Tanh(), nn.Linear(64, 1))
        self.core, self.vocab, self.max_len = core, vocab, max_len

    def see(self, x):
        n = N_OBJ - 1
        tgt = x[:, :FEAT]
        others = x[:, FEAT:FEAT + n * FEAT].view(-1, n, FEAT)
        present = x[:, FEAT + n * FEAT:]
        e = self.other(torch.cat((others, tgt[:, None].expand(-1, n, -1)), -1)) * present[..., None]
        return self.join(torch.cat((self.target(tgt), e.sum(1)), -1))


class Forager(nn.Module):
    """Sees 5 x 5 around itself; hears the keeper once; remembers; moves and picks up.  What it heard steers
    how each cell of its view is seen (FiLM)."""
    def __init__(self, core=128):
        super().__init__()
        self.cell = nn.Conv2d(NCH, CELL, 1)
        self.film = nn.Linear(64, 2 * CELL)
        self.see = nn.Sequential(nn.Linear(CELL * VIEW * VIEW + 2 * SIZE + 1, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.ears = Ears()
        self.memory = nn.GRUCell(64 + 64 + 1, core)
        self.policy = nn.Linear(core, NACT)
        self.value = nn.Sequential(nn.Linear(core + KEEPER_VEC, 64), nn.Tanh(), nn.Linear(64, 1))   # critic also sees what the keeper knows
        self.core = core

    def encode(self, vec, heard_emb):
        n = NCH * VIEW * VIEW
        f = F.relu(self.cell(vec[:, :n].view(-1, NCH, VIEW, VIEW)))
        scale, shift = self.film(heard_emb).chunk(2, -1)
        f = F.relu(f * (1 + scale[:, :, None, None]) + shift[:, :, None, None])
        return self.see(torch.cat((f.flatten(1), vec[:, n:]), -1))

    def step(self, h, vec, heard_emb, fresh):
        return self.memory(torch.cat((self.encode(vec, heard_emb), heard_emb, fresh[:, None]), -1), h)


class Agent(nn.Module):
    """Speaks and listens: a keeper and a forager whose symbols share one embedding, so a word is the same
    vector whether the agent says it or hears it.  In a community the agents take turns as keeper."""
    def __init__(self, vocab=VOCAB, max_len=MAX_LEN):
        super().__init__()
        self.k = Keeper(vocab=vocab, max_len=max_len); self.f = Forager()
        self.f.ears.embedding = self.k.mouth.embedding                  # [VOCAB + 2] rows: the last is the start symbol

    def forager_state(self):
        """The forager's weights in the shape a lone Forager has (its ears never see the start symbol)."""
        sd = self.f.state_dict(); sd['ears.embedding.weight'] = sd['ears.embedding.weight'][:VOCAB + 1].clone()
        return sd
