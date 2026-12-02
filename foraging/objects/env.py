"""The objects world (E2): a batch of 15 x 15 grids simulated together.  See README.md.

A keeper knows which object is needed; a forager searches the grid and picks one up.
Kinds are (shape, top, colour), 4 values each; kind id = shape * 16 + top * 4 + colour.
"""
import torch

SIZE = 15
HOME_LO, HOME_HI = 6, 8
START = (7, 7)
SHAPES = ('block', 'ball', 'cone', 'ring')
TOPS = ('bare', 'cap', 'spike', 'leaf')
COLOURS = ('red', 'blue', 'yellow', 'green')
PARTS = (SHAPES, TOPS, COLOURS)
NK = 64
N_OBJ, N_LOOKALIKE = 8, 2
T_MAX = 60
VIEW = 5                                       # the forager sees VIEW x VIEW cells around itself
R_RIGHT, R_WRONG, R_TICK = 1.0, -0.5, -0.01
CHANNELS = ('wall', 'home', 'object') + tuple(f'shape {s}' for s in SHAPES) + tuple(f'top {t}' for t in TOPS) \
    + tuple(f'colour {c}' for c in COLOURS)
NCH = len(CHANNELS)
UP, DOWN, LEFT, RIGHT, STAY, PICK = range(6)
NACT = 6
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0], [0, 0]])
# eight kinds never seen in training; each shape, top and colour appears in exactly two of them
HELD_OUT = ((0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 3, 3), (0, 1, 2), (1, 2, 3), (2, 3, 0), (3, 0, 1))
STAT_KEYS = ('right', 'wrong', 'timeout', 'ticks')


def kind(s, t, c): return s * 16 + t * 4 + c


def parts(k):
    """[..., 3] shape, top, colour of kind ids k."""
    return torch.stack((k // 16, (k // 4) % 4, k % 4), -1)


def name(k):
    s, t, c = (int(x) for x in parts(torch.tensor(k)))
    return f'{SHAPES[s]}-{TOPS[t]}-{COLOURS[c]}'


HELD_KINDS = torch.tensor([kind(*x) for x in HELD_OUT])
IS_HELD = torch.zeros(NK, dtype=torch.bool); IS_HELD[HELD_KINDS] = True
TRAIN_KINDS = torch.arange(NK)[~IS_HELD]
# fixed random order of the training kinds: rank 1 is the most common
RANK = torch.zeros(NK, dtype=torch.long)
RANK[TRAIN_KINDS[torch.randperm(len(TRAIN_KINDS), generator=torch.Generator().manual_seed(2026))]] = \
    torch.arange(1, len(TRAIN_KINDS) + 1)
# kinds that differ from each kind in exactly one part: [NK, 9]
_P = parts(torch.arange(NK))
NEIGHBOURS = torch.stack([torch.nonzero((_P != _P[k]).sum(1) == 1).squeeze(1) for k in range(NK)])


# fixed random order of each part's values: PART_RANK[i, v] = 1 for the most common value of part i
PART_RANK = torch.stack([torch.randperm(4, generator=torch.Generator().manual_seed(2027 + i)) for i in range(3)]) + 1


def frequencies(zipf=1.0, mode='kinds'):
    """[NK] probability of each kind as target or distractor in training (0 for held-out kinds).

    mode 'kinds': Zipf over the 56 training kinds, in a fixed random order.
    mode 'parts': each part independently Zipf over its 4 values; a kind's frequency is the product, so
    common parts combine freely and most kinds are rare combinations of common parts.
    """
    f = torch.zeros(NK)
    if mode == 'parts':
        P = parts(torch.arange(NK))
        f = torch.stack([PART_RANK[i][P[:, i]].float() ** -zipf for i in range(3)], 1).prod(1)
        f[IS_HELD] = 0
    else:
        f[TRAIN_KINDS] = RANK[TRAIN_KINDS].float() ** -zipf
    return f / f.sum()


def part_features(k):
    """[..., 12] one-hot shape, top and colour."""
    p = parts(k)
    return torch.cat([torch.nn.functional.one_hot(p[..., i], 4).float() for i in range(3)], -1)


def request_features(k, spec):
    """[..., 15] what the keeper knows: the named parts' one-hots (zeros for parts not named), then which
    parts are named.  spec: [..., 3] bool."""
    return torch.cat((part_features(k) * spec.float().repeat_interleave(4, -1), spec.float()), -1)


class World:
    """B episodes.  held_out: 'exclude' (training) or 'only' (every target is a held-out kind).

    p_parts: probabilities that a request names 1, 2 or 3 of the target's parts ("anything red", "a red
    ball", "a red ball with a cap").  Any object with every named part is right.  (0, 0, 1) is E2.
    """

    def __init__(self, B, zipf=1.0, T=T_MAX, device='cpu', generator=None, p_parts=(0.0, 0.0, 1.0), freq_mode='kinds'):
        self.B, self.T, self.device, self.g = B, T, device, generator
        self.p_parts = torch.tensor(p_parts, dtype=torch.float, device=device)
        self.freq = frequencies(zipf, freq_mode).to(device)
        base = torch.zeros(NCH, SIZE + 2 * (VIEW // 2), SIZE + 2 * (VIEW // 2), device=device)
        base[0] = 1                                                          # wall everywhere outside...
        o = VIEW // 2
        base[0, o + 1:o + SIZE - 1, o + 1:o + SIZE - 1] = 0                  # ...the interior
        base[1, o + HOME_LO:o + HOME_HI + 1, o + HOME_LO:o + HOME_HI + 1] = 1
        self.base, self.o = base, o
        cells = [(r, c) for r in range(1, SIZE - 1) for c in range(1, SIZE - 1)
                 if not (HOME_LO <= r <= HOME_HI and HOME_LO <= c <= HOME_HI)]
        self.cells = torch.tensor(cells, device=device)
        self.moves = MOVES.to(device)
        self.neighbours = NEIGHBOURS.to(device); self.is_held = IS_HELD.to(device)

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.g, device=self.device)

    def reset(self, held_out='exclude', n_obj=N_OBJ, radius=SIZE // 2 - 1):
        """n_obj objects, all within `radius` cells (Chebyshev) of the centre; the defaults are the full world."""
        B, dev = self.B, self.device
        n_look = min(N_LOOKALIKE, n_obj - 1)
        if held_out == 'only':
            held = HELD_KINDS.to(dev)
            self.target = held[torch.randint(len(held), (B,), generator=self.g, device=dev)]
        else:
            self.target = torch.multinomial(self.freq.expand(B, NK), 1, generator=self.g).squeeze(1)
        # which parts the request names: held-out tests always name all three
        k = torch.full((B,), 3, device=dev) if held_out == 'only' else \
            1 + torch.multinomial(self.p_parts.expand(B, 3), 1, generator=self.g).squeeze(1)
        self.spec = self._rand(B, 3).argsort(1).argsort(1) < k[:, None]                    # [B, 3] named parts
        # look-alikes: training kinds differing from the target in exactly one *named* part
        nb = self.neighbours[self.target]                                                   # [B, 9]
        differs = (parts(nb) != parts(self.target)[:, None]).float().argmax(-1)            # which part differs
        ok = ~self.is_held[nb] & self.spec.gather(1, differs)
        score = torch.where(ok, self._rand(B, 9), torch.full((B, 9), -1.0, device=dev))
        look = nb.gather(1, score.argsort(1, descending=True)[:, :n_look])
        # the rest from the frequency distribution, never the target's kind
        w = self.freq.expand(B, NK).clone(); w[torch.arange(B, device=dev), self.target] = 0
        if n_obj > 1 + n_look: rest = torch.multinomial(w, n_obj - 1 - n_look, replacement=True, generator=self.g)
        else: rest = torch.zeros(B, 0, dtype=torch.long, device=dev)
        self.kinds = torch.cat((self.target[:, None], look, rest), 1)                        # [B, n_obj], slot 0 is right
        cells = self.cells[(self.cells - SIZE // 2).abs().max(1).values <= radius]
        pick = self._rand(B, len(cells)).argsort(1)[:, :n_obj]
        self.obj_pos = cells[pick]                                                      # [B, n_obj, 2]
        self.pos = torch.tensor(START, device=dev).expand(B, 2).clone()
        self.done = torch.zeros(B, dtype=torch.bool, device=dev); self.t = 0
        self.stats = {k: torch.zeros(B, device=dev) for k in STAT_KEYS}
        return self

    # ------------------------------------------------------------------ percepts
    def render(self):
        """[B, NCH, SIZE + 4, SIZE + 4]: the map, padded with wall so every 5 x 5 view fits."""
        B, dev, o = self.B, self.device, self.o
        m = self.base.expand(B, -1, -1, -1).clone()
        b = torch.arange(B, device=dev)[:, None].expand(B, self.kinds.shape[1])
        r, c = self.obj_pos[..., 0] + o, self.obj_pos[..., 1] + o
        p = parts(self.kinds)
        m[b, 2, r, c] = 1
        for i in range(3): m[b, 3 + 4 * i + p[..., i], r, c] = 1
        return m

    def view(self, full=None):
        """[B, NCH, VIEW, VIEW] around the forager."""
        full = self.render() if full is None else full
        off = torch.arange(VIEW, device=self.device)
        rr = self.pos[:, 0, None] + off; cc = self.pos[:, 1, None] + off              # padded coordinates
        b = torch.arange(self.B, device=self.device)[:, None, None]
        return full[b, :, rr[:, :, None], cc[:, None, :]].permute(0, 3, 1, 2)

    def target_features(self):
        return request_features(self.target, self.spec)

    def matches(self, kinds):
        """[B, n] whether each object has every part the request names."""
        return ((parts(kinds) == parts(self.target)[:, None]) | ~self.spec[:, None]).all(-1)

    # ------------------------------------------------------------------ dynamics
    def step(self, action):
        B, dev = self.B, self.device
        live = ~self.done
        r = torch.zeros(B, device=dev)
        self.pos = (self.pos + self.moves[action] * live[:, None]).clamp(1, SIZE - 2)
        here = (self.obj_pos == self.pos[:, None]).all(-1)                                  # [B, n_obj]
        picked = live & (action == PICK) & here.any(1)
        right = picked & (here & self.matches(self.kinds)).any(1)
        wrong = picked & ~right
        r += R_RIGHT * right.float() + R_WRONG * wrong.float() + R_TICK * live.float()
        self.stats['right'] += right.float(); self.stats['wrong'] += wrong.float(); self.stats['ticks'] += live.float()
        self.t += 1
        timeout = live & ~picked & (self.t >= self.T)
        self.stats['timeout'] += timeout.float()
        self.done = self.done | picked | timeout
        return r * live.float()

    # ------------------------------------------------------------------ helpers
    def describe(self, b):
        objs = ', '.join(f"{name(int(k))}@{tuple(self.obj_pos[b, i].tolist())}" for i, k in enumerate(self.kinds[b]))
        want = '-'.join(PARTS[i][int(v)] if self.spec[b, i] else 'any' for i, v in enumerate(parts(self.target[b])))
        return f"wants {want} | objects: {objs}"
