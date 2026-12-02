"""Keeper and forager for the objects world.  The message encoder (Ears) and word decoder (Mouth)
are the watchtower ones: 16 symbols, up to 8 per utterance, then STOP."""
import torch
from torch import nn
import torch.nn.functional as F
from .env import NCH, SIZE, NACT, VIEW
from foraging.watchtower.agents import Ears, Mouth, VOCAB, MAX_LEN, STOP

TARGET_VEC = 15                                    # the named parts, one-hot, and which parts are named
FORAGER_VEC = NCH * VIEW * VIEW + 2 * SIZE + 1     # view, position, time
CELL = 32                                          # features per cell of the view


class Keeper(nn.Module):
    """Knows the needed object's three parts; speaks once; never moves."""
    def __init__(self, core=128):
        super().__init__()
        self.see = nn.Sequential(nn.Linear(TARGET_VEC, core), nn.ReLU(), nn.Linear(core, core), nn.ReLU())
        self.mouth = Mouth(core)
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
