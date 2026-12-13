"""The grid (10 Dec): the pick game with walking.

Everything about language stays as in the pick game (world.py makes the same maps, the speaker thinks the same way,
the listener reads with its memory and is trained by PPO on the object it ends up with).  What changes is how the
listener gets the object: the map's 8 objects are put on a 15 x 15 grid (home 3 x 3 in the centre, the start at the
centre, 60 ticks), and a forager (one per agent) walks and picks one up.

Understanding, then fetching.  The listener judges the map's objects from the message as in the pick game (its
softmax over the 8 objects: as if it had looked the map over; a simplification, see below).  The forager sees only
5 x 5 cells around itself; in its view a cell holding an object shows that the object is there and how well the
listener thinks it fits the message (the listener's probability for it).  It must search, walk and pick up.
Picking up an object ends the episode (right: +1; wrong: -wrong cost); so does running out of time (-wrong cost).
The listener's PPO uses the object picked up as its action (no pick: no listener update for that episode); the
memory stores remember the episodes where the right object was picked up.

Simplification (first grid version, stated): the listener's probabilities use the whole map, because the memory
listener's scores compare each object with the others (`MemoryListener.judge` pools over the map).  A forager
that has not been near an object still cannot see its score; only its own view is shown to it.  The faithful
version judges only what the forager has seen; it is the next step if walking costs little here.

Curriculum: objects lie within `radius` cells (Chebyshev) of the centre; radius grows from 2 to 6 over the first
`grid_ramp` updates (the old grid grew its world the same way, by gates), so foragers learn to fetch before they
must search.
"""
import torch
from torch import nn
from torch.distributions import Categorical

SIZE, HOME_LO, HOME_HI, START, T_MAX, VIEW = 15, 6, 8, (7, 7), 60, 5
R_TICK = -0.01
UP, DOWN, LEFT, RIGHT, STAY, PICK = range(6)
NACT = 6
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0], [0, 0]])
NCH = 4                                                  # wall, home, object, fit (the listener's probability)
EXTRA = 2 * SIZE + 1                                     # position (one-hot row and column) and time


class GridForager(nn.Module):
    """Sees 5 x 5 cells around itself (walls, home, objects and the listener's fit for each), knows where it is and
    the time; remembers (GRU); moves and picks up."""

    def __init__(self, core=128, cell=16):
        super().__init__()
        self.cell = nn.Conv2d(NCH, cell, 1)
        self.see = nn.Sequential(nn.Linear(cell * VIEW * VIEW + EXTRA, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.memory = nn.GRUCell(64, core)
        self.policy = nn.Linear(core, NACT)
        self.value = nn.Sequential(nn.Linear(core, 64), nn.Tanh(), nn.Linear(64, 1))
        self.core = core

    def encode(self, view, extra):
        """view [N, NCH, VIEW, VIEW], extra [N, EXTRA] -> [N, 64]"""
        return self.see(torch.cat((torch.relu(self.cell(view)).flatten(1), extra), -1))


class Grid:
    """Batched grids for one update's episodes."""

    def __init__(self, device, generator):
        self.dev, self.g = device, generator
        o = VIEW // 2; self.o = o
        base = torch.zeros(NCH, SIZE + 2 * o, SIZE + 2 * o, device=device)
        base[0] = 1; base[0, o + 1:o + SIZE - 1, o + 1:o + SIZE - 1] = 0
        base[1, o + HOME_LO:o + HOME_HI + 1, o + HOME_LO:o + HOME_HI + 1] = 1
        self.base = base
        cells = [(r, c) for r in range(1, SIZE - 1) for c in range(1, SIZE - 1) if not (HOME_LO <= r <= HOME_HI and HOME_LO <= c <= HOME_HI)]
        self.cells = torch.tensor(cells, device=device)
        self.moves = MOVES.to(device)

    def place(self, B, n, radius):
        if torch.is_tensor(radius):          # N1: a radius per episode (a newborn's forager learns from the small one)
            far = (self.cells - SIZE // 2).abs().max(1).values[None, :] > radius[:, None]          # [B, cells]
            if (~far).sum(1).min() < n: raise ValueError(f'a radius holds fewer than {n} cells')
            key = torch.rand(B, len(self.cells), generator=self.g, device=self.dev) + 2.0 * far
            return self.cells[key.argsort(1)[:, :n]]
        cells = self.cells[(self.cells - SIZE // 2).abs().max(1).values <= radius]
        if len(cells) < n: raise ValueError(f'radius {radius} holds fewer than {n} cells')
        return cells[torch.rand(B, len(cells), generator=self.g, device=self.dev).argsort(1)[:, :n]]      # [B, n, 2]

    def full(self, pos_o, fit):
        """[B, NCH, S + 2o, S + 2o]: the maps with objects at pos_o [B, n, 2] and their fit [B, n]."""
        B, n = fit.shape; o = self.o
        m = self.base.expand(B, -1, -1, -1).clone()
        b = torch.arange(B, device=self.dev)[:, None].expand(B, n)
        r, c = pos_o[..., 0] + o, pos_o[..., 1] + o
        m[b, 2, r, c] = 1; m[b, 3, r, c] = fit
        return m

    def view(self, full, pos):
        off = torch.arange(VIEW, device=self.dev)
        rr = pos[:, 0, None] + off; cc = pos[:, 1, None] + off
        b = torch.arange(len(pos), device=self.dev)[:, None, None]
        return full[b, :, rr[:, :, None], cc[:, None, :]].permute(0, 3, 1, 2)

    def extra(self, pos, t):
        oh = torch.nn.functional.one_hot
        return torch.cat((oh(pos[:, 0], SIZE).float(), oh(pos[:, 1], SIZE).float(), torch.full((len(pos), 1), t / T_MAX, device=self.dev)), -1)

    @torch.no_grad()
    def rollout(self, foragers, owner, fit, tidx, wrong, radius, T=T_MAX, sample=True):
        """foragers: one per listener (owner [B] says whose episode it is); fit [B, n] the listener's probabilities;
        tidx [B] the right slot; wrong [B] the cost of a wrong pick (and of picking nothing).
        Returns the record for PPO and picked [B] (the slot picked up, -1 if none)."""
        B, n = fit.shape; dev = self.dev
        pos_o = self.place(B, n, radius)
        full = self.full(pos_o, fit)
        pos = torch.tensor(START, device=dev).expand(B, 2).clone()
        done = torch.zeros(B, dtype=torch.bool, device=dev); picked = torch.full((B,), -1, dtype=torch.long, device=dev)
        h = torch.zeros(B, foragers[0].core, device=dev)
        rec = {k: [] for k in ('view', 'extra', 'alive', 'act', 'lp', 'v', 'r')}
        for t in range(T):
            alive = ~done
            vw, ex = self.view(full, pos), self.extra(pos, t)
            act = torch.full((B,), STAY, dtype=torch.long, device=dev); lp = torch.zeros(B, device=dev); v = torch.zeros(B, device=dev)
            for m, F in enumerate(foragers):
                sl = owner == m
                h[sl] = F.memory(F.encode(vw[sl], ex[sl]), h[sl])
                dist = Categorical(logits=F.policy(h[sl])); a = dist.sample() if sample else dist.logits.argmax(-1)
                act[sl] = a; lp[sl] = dist.log_prob(a); v[sl] = F.value(h[sl]).squeeze(-1)
            pos = (pos + self.moves[act] * alive[:, None]).clamp(1, SIZE - 2)
            here = (pos_o == pos[:, None]).all(-1)                                       # [B, n]
            pick = alive & (act == PICK) & here.any(1)
            slot = here.long().argmax(1)
            picked = torch.where(pick, slot, picked)
            right = pick & (slot == tidx); wrong_p = pick & ~right
            timeout = alive & ~pick & (t == T - 1)
            r = R_TICK * alive.float() + right.float() - wrong * (wrong_p | timeout).float()
            for k, x in (('view', vw), ('extra', ex), ('alive', alive.float()), ('act', act), ('lp', lp), ('v', v), ('r', r)): rec[k].append(x)
            done = done | pick
            if done.all(): break
        d = {k: torch.stack(x) for k, x in rec.items()}
        d['picked'] = picked; d['ticks'] = d['alive'].sum(0)
        return d


def replay(F, d, ix):
    """log-probabilities, entropies and values for episodes ix of a rollout, with gradients."""
    T = d['r'].shape[0]; n = len(ix)
    vw = d['view'][:, ix].reshape(T * n, *d['view'].shape[2:]); ex = d['extra'][:, ix].reshape(T * n, -1)
    e = F.encode(vw, ex).view(T, n, -1)
    h = torch.zeros(n, F.core, device=e.device); hs = []
    for t in range(T):
        h = F.memory(e[t], h); hs.append(h)
    h = torch.stack(hs)
    dist = Categorical(logits=F.policy(h))
    return dist.log_prob(d['act'][:, ix]), dist.entropy(), F.value(h).squeeze(-1)


def gae(r, v, alive, gamma=0.99, lam=0.95):
    T = r.shape[0]; adv = torch.zeros_like(r); last = torch.zeros_like(r[0])
    for t in reversed(range(T)):
        nxt_v = v[t + 1] * alive[t + 1] if t + 1 < T else torch.zeros_like(v[t])
        nxt_a = alive[t + 1] if t + 1 < T else torch.zeros_like(v[t])
        last = (r[t] + gamma * nxt_v - v[t] + gamma * lam * nxt_a * last) * alive[t]
        adv[t] = last
    return adv


def radius_at(u, ramp, lo=2, hi=SIZE // 2 - 1):
    """Objects lie within this many cells of the centre at update u (lo -> hi over `ramp` updates)."""
    if ramp <= 0: return hi
    return int(round(lo + (hi - lo) * min(1.0, u / ramp)))
