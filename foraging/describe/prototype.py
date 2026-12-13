"""The prototype world: every shape has a usual look, and some objects depart from it in one part.

Same grid, parts and agents as the describe world (README.md), except where objects come from:

* Each of the 5 shapes has a prototype: a fixed top, colour and pattern (cups are usually white,
  spotted, with a cap ...).  Each value of each part is the prototype of exactly one shape.
* An object is its shape's prototype, or, with probability `dev`, departs from it in exactly one part
  (top, colour or pattern), taking one of the other four values.  So there are 5 typical kinds and 60
  departures.
* 15 departures are never seen in training (held out): for each part and each value, one shape that
  never shows that value.  Every departing value is still seen on three other shapes, so "red" can be
  learned on balls and cones and tested on a red cup.
* The keeper knows the target's four parts and nothing about the map.
* Maps: the target, and with probability `contrast` an object of the same shape that differs from it in
  one part: the prototype if the target departs, a departure if the target is the prototype (only once
  departures exist).  Other objects are drawn from the same distribution as targets; none is the
  target's kind.
* Foils (`odd`, 0 by default): when the target departs, each of two more slots holds, with probability
  `odd`, an object that makes "the unusual one" ambiguous:
    - shape foil: another shape departing the same way (a red cup next to a red ball), so the shape must
      be said;
    - part foil: the same shape departing in another part (a red cup next to a horned cup), so what
      departs must be said.
  With `value_foil` a third slot holds, with the same probability, a value foil: the same shape departing in
  the same part with another value (a red cup next to a blue cup), so how it departs must be said.  Without
  it, only about 7% of maps with a departing target need the value at all.
  The usual version of the target's shape still appears as the contrast, so the bare name keeps its use.
* Costs of failure (set per update by training's nursery-to-school schedule; defaults are the old world):
  `wrong_cost` for each wrong pick (0.5), `timeout_cost` when the episode ends with nothing picked (0), and
  `retry`: a wrong pick removes that object and the forager keeps looking (off: a wrong pick ends the
  episode).  With retry, stats['wrong'] counts wrong picks per episode; right + timeout = 1.  `retry` may
  also be a share: each episode allows retry with that probability (school phases it out).

`dev` is set per update by training: 0 at first ("absorb": the prototypes alone), then ramped up; or
fixed from the start ("mixed").
"""
import math
import torch
from .env import World, NP, NV, NK, FEAT, N_OBJ, N_SHAPE, OFFSET, parts, part_features, PARTS, PART_NAMES

if N_SHAPE % NV: raise ValueError(f'the prototype world needs a multiple of {NV} shapes (DESCRIBE_SHAPES)')


def _prototypes():
    """[N_SHAPE, 4]: each shape's prototype; part 0 is the shape itself.  The first 5 shapes are the original
    world's.  With more shapes, each further block of 5 takes every value of every part once more (so each value
    is the prototype of N_SHAPE / 5 shapes), and no two shapes share prototype values in more than one part."""
    g = torch.Generator().manual_seed(2041)
    first = [torch.randperm(NV, generator=g) for _ in range(NP - 1)]
    P = torch.stack([torch.arange(NV)] + first, 1)
    g2 = torch.Generator().manual_seed(2043)
    while len(P) < N_SHAPE:
        s0 = len(P)
        while True:
            B = torch.stack([torch.arange(s0, s0 + NV)] + [torch.randperm(NV, generator=g2) for _ in range(NP - 1)], 1)
            Q = torch.cat((P, B))
            shared = (Q[:, None, 1:] == Q[None, :, 1:]).sum(-1)              # [n, n] parts with the same prototype value
            if (shared - torch.diag(torch.diag(shared))).max() <= 1: break
        P = Q
    return P


PROTO = _prototypes()                                                 # [N_SHAPE, 4]
OWNS = torch.zeros(N_SHAPE, NP, NV, dtype=torch.bool)                # OWNS[s, q, v]: shape s's prototype has value v in part q
for q in range(1, NP): OWNS[torch.arange(N_SHAPE), q, PROTO[:, q]] = True
OWNER = OWNS.long().argmax(0)                                         # OWNER[q, v]: the (first) shape whose prototype has v
_BASE = torch.tensor([NV ** (NP - 1 - i) for i in range(NP)])


def kind_of(P): return (P * _BASE.to(P.device)).sum(-1)


def _held_departures():
    """[N_SHAPE, 4, 5] bool: (shape, part, value) departures never seen in training.  For each part and value, one
    shape whose prototype does not have the value; within a part every value on a different shape, and no shape
    loses more than its share (one value per part with 5 shapes, at most 2 in all with 10)."""
    g = torch.Generator().manual_seed(2042)
    cap = math.ceil((NP - 1) * NV / N_SHAPE)
    H = torch.zeros(N_SHAPE, NP, NV, dtype=torch.bool)
    for q in range(1, NP):
        while True:
            sigma = torch.randperm(N_SHAPE, generator=g)[:NV]       # value v is held out on shape sigma[v]
            if (~OWNS[sigma, q, torch.arange(NV)]).all() and (H.sum((1, 2))[sigma] < cap).all(): break
        H[sigma, q, torch.arange(NV)] = True
    return H


HELD_DEP = _held_departures()
TYPICAL_KINDS = kind_of(PROTO)                                         # [5]


def departure(s, q, v):
    """The kind of shape s departing from its prototype in part q with value v."""
    P = PROTO[s].clone(); P[..., q] = v; return kind_of(P)


HELD_KINDS = torch.stack([departure(s, q, v) for s, q, v in HELD_DEP.nonzero().tolist()])            # [15]
ALL_DEPARTURES = torch.stack([departure(s, q, v) for s in range(N_SHAPE) for q in range(1, NP) for v in range(NV)
                              if v != int(PROTO[s, q])])                                              # [60]


def describe_kind(k):
    """'cup' for a typical cup, 'cup +red' for a cup that departs in colour."""
    p = parts(torch.as_tensor(k)); s = int(p[0])
    diff = [f'+{PARTS[q][int(p[q])]}' for q in range(1, NP) if int(p[q]) != int(PROTO[s, q])]
    return ' '.join([PARTS[0][s]] + diff)


class ProtoWorld(World):
    def __init__(self, B, dev=0.0, contrast=0.5, odd=0.0, wrong_cost=0.5, timeout_cost=0.0, retry=False, value_foil=False, **kw):
        kw.pop('category', None); kw.pop('confuse', None); kw.pop('confusion', None)
        super().__init__(B, blind=True, **kw)
        self.dev, self.contrast, self.odd, self.value_foil = dev, contrast, odd, value_foil
        self.wrong_cost, self.timeout_cost, self.retry = wrong_cost, timeout_cost, retry
        self.owns = OWNS.to(self.device)
        d = self.device
        self.proto, self.held_dep = PROTO.to(d), HELD_DEP.to(d)
        self.is_held = torch.zeros(NK, dtype=torch.bool, device=d); self.is_held[HELD_KINDS.to(d)] = True

    def _sample(self, n, dev, shape=None, force_departure=False, avoid_part=None):
        """[n, 4] objects: the prototype of a random (or given) shape, departing in one part with probability dev
        (always, if force_departure), never into a held-out departure; never in part avoid_part[i] if given."""
        d = self.device
        s = self._randint(N_SHAPE, (n,)) if shape is None else shape
        P = self.proto[s].clone()
        go = torch.ones(n, dtype=torch.bool, device=d) if force_departure else self._rand(n) < dev
        q = 1 + self._randint(NP - 1, (n,))
        if avoid_part is not None:                                # one of the other two parts
            q = torch.where(avoid_part > 0, 1 + (avoid_part - 1 + 1 + self._randint(NP - 2, (n,))) % (NP - 1), q)
        allowed = torch.ones(n, NV, dtype=torch.bool, device=d)
        allowed[torch.arange(n, device=d), self.proto[s, q]] = False
        allowed &= ~self.held_dep[s, q]
        v = (self._rand(n, NV) + allowed.float()).argmax(1)
        P[torch.arange(n, device=d), q] = torch.where(go, v, P[torch.arange(n, device=d), q])
        return P

    def reset(self, held_out='exclude', n_obj=N_OBJ, radius=None, target=None, need=None):
        from foraging.objects.env import SIZE, START, STAT_KEYS
        radius = SIZE // 2 - 1 if radius is None else radius
        B, dev = self.B, self.device
        if target is not None: T = parts(target.to(dev))
        elif held_out == 'only': T = parts(HELD_KINDS.to(dev)[self._randint(len(HELD_KINDS), (B,))])
        else: T = self._sample(B, self.dev)
        self.target = kind_of(T)
        self.need = torch.zeros(B, NP, dtype=torch.bool, device=dev)              # kept for the shared code
        s = T[:, 0]
        typical = (T == self.proto[s]).all(1)
        departs = ~typical
        q_t = (T != self.proto[s]).long().argmax(1)                # the part the target departs in (0 if typical)
        q_t = q_t.clamp(min=1)                                    # typical targets get no foils; keep indices valid
        v_t = T[torch.arange(B, device=dev), q_t]
        objs = [T]
        for j in range(n_obj - 1):
            D = self._sample(B, self.dev)
            if j == 0:                                            # the contrast: same shape, one part different
                if self.dev > 0: C = torch.where(typical[:, None], self._sample(B, 0, shape=s, force_departure=True), self.proto[s])
                else: C = torch.where(typical[:, None], D, self.proto[s])
                use = self._rand(B) < self.contrast
                D = torch.where(use[:, None], C, D)
            if j == 1 and self.odd > 0:                            # shape foil: another shape departing the same way
                ok = torch.ones(B, N_SHAPE, dtype=torch.bool, device=dev)
                ok[torch.arange(B, device=dev), s] = False
                ok &= ~self.owns[:, q_t, v_t].T                        # no shape whose prototype has the value
                ok &= ~self.held_dep[:, q_t, v_t].T
                s2 = (self._rand(B, N_SHAPE) + ok.float()).argmax(1)
                F = self.proto[s2].clone(); F[torch.arange(B, device=dev), q_t] = v_t
                D = torch.where((departs & (self._rand(B) < self.odd))[:, None], F, D)
            if j == 2 and self.odd > 0:                            # part foil: same shape, departing in another part
                F = self._sample(B, 0, shape=s, force_departure=True, avoid_part=q_t)
                D = torch.where((departs & (self._rand(B) < self.odd))[:, None], F, D)
            if j == 3 and self.odd > 0 and self.value_foil:       # value foil: same shape, same part, another value
                r = torch.arange(B, device=dev)
                ok = torch.ones(B, NV, dtype=torch.bool, device=dev)
                ok[r, self.proto[s, q_t]] = False; ok[r, v_t] = False
                ok &= ~self.held_dep[s, q_t]
                F = self.proto[s].clone(); F[r, q_t] = (self._rand(B, NV) + ok.float()).argmax(1)
                D = torch.where((departs & (self._rand(B) < self.odd))[:, None], F, D)
            same = (D == T).all(1)                                # never a second copy of the target's kind
            other = (s + 1 + self._randint(N_SHAPE - 1, (B,))) % N_SHAPE
            D = torch.where(same[:, None], self.proto[other], D)
            objs.append(D)
        P = torch.stack(objs, 1)
        self.kinds = kind_of(P)
        cells = self.cells[(self.cells - SIZE // 2).abs().max(1).values <= radius]
        self.obj_pos = cells[self._rand(B, len(cells)).argsort(1)[:, :n_obj]]
        self.pos = torch.tensor(START, device=dev).expand(B, 2).clone()
        self.done = torch.zeros(B, dtype=torch.bool, device=dev); self.t = 0
        self.gone = torch.zeros(B, n_obj, dtype=torch.bool, device=dev)       # objects removed by a wrong pick (retry)
        self.retry_on = self._rand(B) < float(self.retry)                     # episodes that allow retry
        self.stats = {k: torch.zeros(B, device=dev) for k in STAT_KEYS}
        return self

    def render(self):
        """As World.render, without the objects a wrong pick removed."""
        B, dev, o = self.B, self.device, self.o
        m = self.base.expand(B, -1, -1, -1).clone()
        b, i = (~self.gone).nonzero(as_tuple=True)
        r, c = self.obj_pos[b, i, 0] + o, self.obj_pos[b, i, 1] + o
        p = parts(self.kinds[b, i])
        m[b, 2, r, c] = 1
        for q in range(NP): m[b, 3 + OFFSET[q] + p[:, q], r, c] = 1
        return m

    def step(self, action):
        from foraging.objects.env import SIZE, R_RIGHT, R_TICK, PICK
        B, dev = self.B, self.device
        live = ~self.done
        r = torch.zeros(B, device=dev)
        self.pos = (self.pos + self.moves[action] * live[:, None]).clamp(1, SIZE - 2)
        here = (self.obj_pos == self.pos[:, None]).all(-1) & ~self.gone
        picked = live & (action == PICK) & here.any(1)
        right = picked & (here & (self.kinds == self.target[:, None])).any(1)
        wrong = picked & ~right
        self.t += 1
        ends = right | (wrong & ~self.retry_on)
        timeout = live & ~ends & (self.t >= self.T)
        r += R_RIGHT * right.float() - self.wrong_cost * wrong.float() + R_TICK * live.float() - self.timeout_cost * timeout.float()
        self.gone |= here & (wrong & self.retry_on)[:, None]
        self.stats['right'] += right.float(); self.stats['wrong'] += wrong.float(); self.stats['ticks'] += live.float()
        self.stats['timeout'] += timeout.float()
        self.done = self.done | ends | timeout
        return r * live.float()

    def target_features(self):
        """The keeper knows the target's parts only."""
        B = self.B
        return torch.cat((part_features(self.target), torch.zeros(B, (N_OBJ - 1) * FEAT + N_OBJ - 1, device=self.device)), -1)

    def oracle_tokens(self):
        """A scripted, ideal description (diagnostic, --oracle): the shape (symbol 0 to N_SHAPE - 1); then, only if the
        target departs, the part that departs (N_SHAPE + 0, 1, 2: top, colour, pattern; 5, 6, 7 with 5 shapes) and its value (N_SHAPE + 3 + value: 8-12 with 5 shapes); then STOP.
        A word per prototype, and a mark plus a value word for the departure."""
        from foraging.watchtower.agents import STOP, MAX_LEN
        B, dev = self.B, self.device
        T = parts(self.target); s = T[:, 0]
        tok = torch.full((B, MAX_LEN), STOP, dtype=torch.long, device=dev)
        tok[:, 0] = s
        departs = ~(T == self.proto[s]).all(1)
        q = (T != self.proto[s]).long().argmax(1).clamp(min=1)
        tok[:, 1] = torch.where(departs, N_SHAPE - 1 + q, tok[:, 1])
        tok[:, 2] = torch.where(departs, N_SHAPE + 3 + T[torch.arange(B, device=dev), q], tok[:, 2])
        return tok
