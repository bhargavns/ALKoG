"""The describe world (E3): a batch of 15 x 15 grids simulated together.  See README.md.

Kinds have four parts with five values each (625 kinds); kind id = sum of part values in base 5, shape
first.  A few head kinds are common; the rest of the requests are spread over a large tail.  Each map is
built so that one specific set of the target's parts is needed to pick it out.
"""
import os
import torch
from foraging.objects.env import SIZE, HOME_LO, HOME_HI, START, T_MAX, VIEW, R_RIGHT, R_WRONG, R_TICK, MOVES, \
    STAT_KEYS, UP, DOWN, LEFT, RIGHT, STAY, PICK, NACT

# The number of shapes is 5 unless DESCRIBE_SHAPES is set before import (the bigger prototype world: 10).  The
# other parts keep 5 values each.  Kind ids are mixed radix with the shape first, so with 5 shapes every id,
# feature and channel is as before.  The E3 world (World.reset) needs 5 shapes.
N_SHAPE = int(os.environ.get('DESCRIBE_SHAPES', 5))
ALL_SHAPES = ('block', 'ball', 'cone', 'ring', 'cup', 'bowl', 'star', 'drum', 'bell', 'box')
SHAPES = ALL_SHAPES[:N_SHAPE] + tuple(f'shape{i}' for i in range(len(ALL_SHAPES), N_SHAPE))
TOPS = ('bare', 'cap', 'spike', 'leaf', 'horn')
COLOURS = ('red', 'blue', 'yellow', 'green', 'white')
PATTERNS = ('plain', 'striped', 'spotted', 'checked', 'dotted')
PARTS = (SHAPES, TOPS, COLOURS, PATTERNS)
PART_NAMES = ('shape', 'top', 'colour', 'pattern')
NP, NV = 4, 5                                   # parts, values per part other than the shape
SIZES = (N_SHAPE, NV, NV, NV)                   # values of each part
OFFSET = tuple(sum(SIZES[:i]) for i in range(NP))   # where each part's one-hot starts in a feature vector
NK = N_SHAPE * NV ** (NP - 1)                   # 625 kinds with 5 shapes
N_OBJ = 8
CHANNELS = ('wall', 'home', 'object') + tuple(f'{n} {v}' for n, vals in zip(PART_NAMES, PARTS) for v in vals)
NCH = len(CHANNELS)                             # 23 with 5 shapes
FEAT = sum(SIZES)                               # one-hot parts of one object (20 with 5 shapes)
N_HELD, N_HEAD = 60, 8
P_NEED = (0.3, 0.4, 0.2, 0.1)                   # probability that 1, 2, 3 or 4 parts are needed
_BASE = torch.tensor([NV ** (NP - 1 - i) for i in range(NP)])


def kind(*p): return int(sum(int(v) * int(b) for v, b in zip(p, _BASE)))


def parts(k):
    """[..., 4] shape, top, colour, pattern of kind ids k."""
    return torch.stack([k // int(_BASE[0])] + [(k // int(b)) % NV for b in _BASE[1:]], -1)


def name(k):
    return '-'.join(PARTS[i][int(v)] for i, v in enumerate(parts(torch.tensor(k))))


def part_features(k):
    """[..., FEAT] one-hot parts (20 with 5 shapes)."""
    p = parts(k)
    return torch.cat([torch.nn.functional.one_hot(p[..., i], SIZES[i]).float() for i in range(NP)], -1)


def _held_out():
    """60 kinds never seen in training, drawn at random, with every part value among them."""
    g = torch.Generator().manual_seed(2031)
    while True:
        held = torch.randperm(NK, generator=g)[:N_HELD]
        P = parts(held)
        if all(len(set(P[:, i].tolist())) == SIZES[i] for i in range(NP)): return held.sort().values


HELD_KINDS = _held_out()
IS_HELD = torch.zeros(NK, dtype=torch.bool); IS_HELD[HELD_KINDS] = True
TRAIN_KINDS = torch.arange(NK)[~IS_HELD]
HEAD_KINDS = TRAIN_KINDS[torch.randperm(len(TRAIN_KINDS), generator=torch.Generator().manual_seed(2032))[:N_HEAD]]
IS_HEAD = torch.zeros(NK, dtype=torch.bool); IS_HEAD[HEAD_KINDS] = True
# the closed condition: 56 training kinds (the head among them), Zipf over them as in E2
CLOSED_KINDS = torch.cat((HEAD_KINDS, TRAIN_KINDS[~IS_HEAD[TRAIN_KINDS]][
    torch.randperm(len(TRAIN_KINDS) - N_HEAD, generator=torch.Generator().manual_seed(2033))[:56 - N_HEAD]]))


def frequencies(mode='open', head_share=0.5):
    """[NK] probability of each kind as target or distractor in training (0 for held-out kinds).

    'open': the head (8 kinds) takes `head_share` of requests, Zipf within it; the rest is spread evenly over
    the other 557 training kinds.  'closed': Zipf (exponent 1) over 56 kinds, as in E2.
    """
    f = torch.zeros(NK)
    if mode == 'closed':
        f[CLOSED_KINDS] = 1 / torch.arange(1, len(CLOSED_KINDS) + 1).float()
        return f / f.sum()
    zipf = 1 / torch.arange(1, N_HEAD + 1).float()
    f[HEAD_KINDS] = head_share * zipf / zipf.sum()
    tail = TRAIN_KINDS[~IS_HEAD[TRAIN_KINDS]]
    f[tail] = (1 - head_share) / len(tail)
    return f


class World:
    """B episodes.  held_out: 'exclude' (training) or 'only' (every target is a held-out kind; the other objects
    are training kinds).  Objects other than the target are always training kinds."""

    def __init__(self, B, mode='open', T=T_MAX, device='cpu', generator=None, p_need=P_NEED, blind=False, head_share=0.5,
                 category=False, confuse=0.0, confusion=None):
        # category: the request names only the needed parts ("the white one", "the white cup"), and the keeper
        # knows only the request: not the target's other parts, not the map.
        self.B, self.T, self.device, self.g, self.blind, self.category = B, T, device, generator, blind or category, category
        self.freq = frequencies(mode, head_share).to(device)
        # confuse: share of maps whose look-alikes and other objects are built to test values the keeper currently
        # lumps together.  confusion [20, 20] (bool): which part values share a message (see confusion_from).
        self.confuse = confuse
        self.confusion = (torch.zeros(FEAT, FEAT, dtype=torch.bool) if confusion is None else confusion.bool()).to(device)
        self.p_need = torch.tensor(p_need, dtype=torch.float, device=device)
        o = VIEW // 2
        base = torch.zeros(NCH, SIZE + 2 * o, SIZE + 2 * o, device=device)
        base[0] = 1; base[0, o + 1:o + SIZE - 1, o + 1:o + SIZE - 1] = 0
        base[1, o + HOME_LO:o + HOME_HI + 1, o + HOME_LO:o + HOME_HI + 1] = 1
        self.base, self.o = base, o
        cells = [(r, c) for r in range(1, SIZE - 1) for c in range(1, SIZE - 1)
                 if not (HOME_LO <= r <= HOME_HI and HOME_LO <= c <= HOME_HI)]
        self.cells = torch.tensor(cells, device=device)
        self.moves = MOVES.to(device); self.is_held = IS_HELD.to(device); self.base5 = _BASE.to(device)

    def _rand(self, *shape): return torch.rand(*shape, generator=self.g, device=self.device)

    def _randint(self, hi, shape): return torch.randint(hi, shape, generator=self.g, device=self.device)

    def _kind(self, P): return (P * self.base5).sum(-1)

    def _change(self, P, part):
        """P [n, 4] with `part` [n] changed to another value, chosen at random among the values that give a
        training kind (any other value if none does)."""
        n = len(P); idx = torch.arange(n, device=self.device)
        cand = []
        for s in range(1, NV):
            Q = P.clone(); Q[idx, part] = (P[idx, part] + s) % NV; cand.append(Q)
        cand = torch.stack(cand, 1)                                                       # [n, 4, 4]
        ok = ~self.is_held[self._kind(cand)]
        score = self._rand(n, NV - 1) + ok.float()                                        # valid values first
        return cand[idx, score.argmax(1)]

    def reset(self, held_out='exclude', n_obj=N_OBJ, radius=SIZE // 2 - 1, target=None, need=None):
        """n_obj objects within `radius` cells (Chebyshev) of the centre.  target [B] and need [B, 4] (bool) can be
        given (analysis); otherwise they are drawn as in training."""
        if N_SHAPE != NV: raise ValueError('the E3 world has 5 shapes (unset DESCRIBE_SHAPES)')
        B, dev = self.B, self.device
        if target is not None: self.target = target.to(dev)
        elif held_out == 'only': self.target = HELD_KINDS.to(dev)[self._randint(N_HELD, (B,))]
        else: self.target = torch.multinomial(self.freq.expand(B, NK), 1, generator=self.g).squeeze(1)
        kmax = min(NP, n_obj - 1)
        if need is not None: self.need = need.to(dev).bool()
        else:
            p = self.p_need.clone(); p[kmax:] = 0
            k = 1 + torch.multinomial(p.expand(B, NP), 1, generator=self.g).squeeze(1)
            self.need = self._rand(B, NP).argsort(1).argsort(1) < k[:, None]
        T = parts(self.target)
        k = self.need.sum(1)
        order = (~self.need).float().argsort(dim=1, stable=True)                              # needed parts first
        objs = [T]
        for j in range(n_obj - 1):
            # slot j + 1: a look-alike for the j-th needed part (the target with only that part changed), or,
            # once the needed parts are used up, an ordinary object that differs in at least one needed part
            L = self._change(T, order[:, min(j, NP - 1)])
            D = parts(torch.multinomial(self.freq.expand(B, NK), 1, replacement=True, generator=self.g).squeeze(1))
            same = ((D == T) | ~self.need).all(1)
            part = (self._rand(B, NP) * self.need).argmax(1)                              # a random needed part
            D = torch.where(same[:, None], self._change(D, part), D)
            objs.append(torch.where((j < k)[:, None], L, D))
        P = torch.stack(objs, 1)                                                          # [B, n_obj, 4]
        if self.confuse > 0 and self.confusion.any(): P = self._confuse(P, T, order, k)
        self.kinds = self._kind(P)                                                        # [B, n_obj], slot 0 is right
        cells = self.cells[(self.cells - SIZE // 2).abs().max(1).values <= radius]
        self.obj_pos = cells[self._rand(B, len(cells)).argsort(1)[:, :n_obj]]
        self.pos = torch.tensor(START, device=dev).expand(B, 2).clone()
        self.done = torch.zeros(B, dtype=torch.bool, device=dev); self.t = 0
        self.stats = {k: torch.zeros(B, device=dev) for k in STAT_KEYS}
        return self

    def _pick_value(self, rows, on):
        """For rows [n, m] (bool), a random True column per row; `on` [n] says whether any was possible."""
        has = rows.any(1)
        col = (self._rand(*rows.shape) + rows.float()).argmax(1)
        return col, on & has

    def _confuse(self, P, T, order, k):
        """On a `confuse` share of maps, rebuild objects around the values the keeper lumps with the target's:
        each look-alike takes, in its changed part, a value that shares the target value's message (when one
        exists), and each other object takes such a value in the needed part or in a part that is not needed.
        The map's rules still hold: only the target fits the request.  Kinds that would be held out are left
        as they were."""
        B, n = P.shape[:2]; idx = torch.arange(B, device=self.device)
        on = self._rand(B) < self.confuse
        Pc = P.clone()
        rnd_need = (self._rand(B, NP) * self.need).argmax(1)                                   # a needed part
        for j in range(1, n):
            look = (j - 1) < k                                                            # a look-alike slot
            i = torch.where(look, order[:, min(j - 1, NP - 1)], rnd_need)                # its changed / needed part
            t = T[idx, i]
            row = self.confusion[i * NV + t]                                              # [B, 20] lumped with t
            # look-alike: in its changed part, a value lumped with the target's
            v, ok = self._pick_value(row.view(B, NP, NV)[idx, i], on & look)
            Q = Pc[:, j].clone(); Q[idx, i] = torch.where(ok, v, Q[idx, i])
            Pc[:, j] = torch.where((ok & ~self.is_held[self._kind(Q)])[:, None], Q, Pc[:, j])
            # other objects: a lumped value in that needed part, or in a part that is not needed
            allowed = (~self.need).repeat_interleave(NV, 1)
            allowed[idx[:, None], (i * NV)[:, None] + torch.arange(NV, device=self.device)] = True
            allowed[idx, i * NV + t] = False
            col, ok = self._pick_value(row & allowed, on & ~look)
            q, v = col // NV, col % NV
            Q = Pc[:, j].clone(); Q[idx, q] = torch.where(ok, v, Q[idx, q])
            fits = ((Q == T) | ~self.need).all(1)
            Pc[:, j] = torch.where((ok & ~fits & ~self.is_held[self._kind(Q)])[:, None], Q, Pc[:, j])
        return Pc

    # ------------------------------------------------------------------ percepts
    def render(self):
        B, dev, o = self.B, self.device, self.o
        m = self.base.expand(B, -1, -1, -1).clone()
        b = torch.arange(B, device=dev)[:, None].expand(B, self.kinds.shape[1])
        r, c = self.obj_pos[..., 0] + o, self.obj_pos[..., 1] + o
        p = parts(self.kinds)
        m[b, 2, r, c] = 1
        for i in range(NP): m[b, 3 + OFFSET[i] + p[..., i], r, c] = 1
        return m

    def view(self, full=None):
        full = self.render() if full is None else full
        off = torch.arange(VIEW, device=self.device)
        rr = self.pos[:, 0, None] + off; cc = self.pos[:, 1, None] + off
        b = torch.arange(self.B, device=self.device)[:, None, None]
        return full[b, :, rr[:, :, None], cc[:, None, :]].permute(0, 3, 1, 2)

    def target_features(self):
        """What the keeper knows: the target's parts, then every other object on the map as an unordered set
        (their parts, padded with zeros to N_OBJ - 1 objects), then which set slots hold an object.
        A blind keeper's set is empty."""
        B, n = self.B, self.kinds.shape[1]
        others = part_features(self.kinds[:, 1:])                                        # [B, n - 1, 20]
        present = torch.ones(B, n - 1, device=self.device)
        if self.blind: others = others * 0; present = present * 0
        if self.category:                                                                # only the requested parts
            req = part_features(self.target).view(B, NP, NV) * self.need[..., None]
            return torch.cat((req.flatten(1), torch.zeros(B, (N_OBJ - 1) * FEAT + N_OBJ - 1, device=self.device)), -1)
        pad = N_OBJ - n
        others = torch.cat((others, torch.zeros(B, pad, FEAT, device=self.device)), 1)
        present = torch.cat((present, torch.zeros(B, pad, device=self.device)), 1)
        return torch.cat((part_features(self.target), others.flatten(1), present), -1)

    def oracle_tokens(self):
        """A fixed, perfect description (diagnostic): for each needed part in turn, the part (symbol 0-3)
        then its value (symbol 4-8), then STOP."""
        B, dev = self.B, self.device
        from foraging.watchtower.agents import STOP, MAX_LEN
        tok = torch.full((B, MAX_LEN), STOP, dtype=torch.long, device=dev)
        P = (self.target[:, None] // self.base5) % NV                                     # [B, 4] part values
        order = (~self.need).float().argsort(dim=1, stable=True)
        for j in range(NP):
            i = order[:, j]; on = j < self.need.sum(1)
            tok[:, 2 * j] = torch.where(on, i, tok[:, 2 * j])
            tok[:, 2 * j + 1] = torch.where(on, 4 + P.gather(1, i[:, None])[:, 0], tok[:, 2 * j + 1])
        return tok

    # ------------------------------------------------------------------ dynamics
    def step(self, action):
        B, dev = self.B, self.device
        live = ~self.done
        r = torch.zeros(B, device=dev)
        self.pos = (self.pos + self.moves[action] * live[:, None]).clamp(1, SIZE - 2)
        here = (self.obj_pos == self.pos[:, None]).all(-1)
        picked = live & (action == PICK) & here.any(1)
        right = picked & (here & (self.kinds == self.target[:, None])).any(1)
        wrong = picked & ~right
        r += R_RIGHT * right.float() + R_WRONG * wrong.float() + R_TICK * live.float()
        self.stats['right'] += right.float(); self.stats['wrong'] += wrong.float(); self.stats['ticks'] += live.float()
        self.t += 1
        timeout = live & ~picked & (self.t >= self.T)
        self.stats['timeout'] += timeout.float()
        self.done = self.done | picked | timeout
        return r * live.float()

    def describe(self, b):
        objs = ', '.join(f"{name(int(k))}@{tuple(self.obj_pos[b, i].tolist())}" for i, k in enumerate(self.kinds[b]))
        need = '+'.join(PART_NAMES[i] for i in range(NP) if self.need[b, i])
        return f"wants {name(int(self.target[b]))} (needs {need}) | objects: {objs}"


KEEPER_VEC = FEAT + (N_OBJ - 1) * FEAT + (N_OBJ - 1)


def request_vectors(device='cpu'):
    """[20, KEEPER_VEC]: what a category keeper hears for each one-value request (shape block ... pattern dotted)."""
    v = torch.zeros(FEAT, KEEPER_VEC, device=device); v[torch.arange(FEAT), torch.arange(FEAT)] = 1
    return v


def confusion_from(messages):
    """[20, 20] bool: part values (one-value requests, in order) whose messages are the same, other than themselves."""
    m = list(messages)
    C = torch.tensor([[a == b for b in m] for a in m])
    return C & ~torch.eye(len(m), dtype=torch.bool)
