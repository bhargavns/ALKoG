"""The pick game: the prototype world without the grid.  A listener sees every object at once and picks one.

Objects are (shape, top, colour, pattern, count).  Every shape has a prototype (its usual top, colour and
pattern); an object is typical or departs from its prototype in one or two parts.  `count` is 0 for one object
(the prototype for every shape) and 1 or 2 for "two" and "three" (only when `number` > 0).

Three kinds of request:
* kind:      the speaker knows the target object; the map holds foils that make each word necessary.
* category:  the speaker knows only one value of one part ("the red one"); exactly one object has it.
* relation:  "X by Y": two identical X and two identical Y on a ring; the target is the X next to a Y.

Every map is built so that the scripted adults' message picks out exactly one object (tests check this with a
rule-based interpreter, adults.interpret).  Slots are shuffled, so position carries no information; `roles`
says what each slot is (target, which foil, other), which is how the analyses tell which word was not heard.

Sizes are set at run time (no environment variables).  Everything is batched torch on one device.
"""
from dataclasses import dataclass
import math
import torch

import os
NV = int(os.environ.get('ALKOG_PICK_NV', 5))   # values per part (13 Dec, E9 B: 8, set before import; WorldCfg.values must agree)
NPART = 3                    # top, colour, pattern
NCOUNT = 3                   # one, two, three
PART_NAMES = ('top', 'colour', 'pattern')
VALUE_NAMES = (('bare', 'cap', 'spike', 'leaf', 'horn', 'fin', 'knob', 'ring'), ('red', 'blue', 'yellow', 'green', 'white', 'black', 'orange', 'purple'),
               ('plain', 'striped', 'spotted', 'checked', 'dotted', 'wavy', 'zigzag', 'starred'))     # the first NV of each are used
SHAPE_NAMES = ('block', 'ball', 'cone', 'ring', 'cup', 'bowl', 'star', 'drum', 'bell', 'box', 'vase', 'coin') + tuple(f'shape{i}' for i in range(12, 20))
COUNT_NAMES = ('', 'x2', 'x3')

TYP, TRAIN, HELD, RELEASE, INVALID = 0, 1, 2, 3, 4          # status of a kind
REQ_KIND, REQ_CAT, REQ_REL = 0, 1, 2                         # request types
# roles of the slots on a map
R_TARGET, R_CONTRAST, R_SHAPE, R_PARTA, R_PARTB, R_VALUE, R_COUNT, R_OTHER, R_LAND, R_TWIN, R_LTWIN, R_CONF, R_SHARE = range(13)
ROLE_NAMES = ('target', 'contrast', 'shape_foil', 'part_foil_a', 'part_foil_b', 'value_foil', 'count_foil', 'other',
              'landmark', 'twin', 'landmark_twin', 'confuser', 'shares_second')


NOUN_GRAMMARS = ('arapaho', 'english')                       # 14 Dec: real nouns with number marking (E10, E11)


def noun_grammar(name):
    """The module that holds a noun grammar's nouns and forms (arapaho.py, english.py)."""
    if name == 'arapaho':
        from . import arapaho as G
    elif name == 'english':
        from . import english as G
    else:
        raise ValueError(name)
    return G


@dataclass
class WorldCfg:
    n_shapes: int = 10
    n_obj: int = 8
    dev: float = 0.3            # final share of objects that depart
    two_part: float = 0.0       # final share of departures that are in two parts
    plural: bool = False        # 13 Dec, E10: number is marked one vs more than one: the count foil is the same object
                                # in the other number, and no scene holds the target again in another plural count
    shape_weights: tuple = ()   # E10: relative frequency of each shape (empty: all alike)
    held_plural: tuple = ()     # E10: shapes never met as more than one while the world's plural_open is False
    values: int = 5             # 13 Dec, E9 B: values per part; must equal world.NV (environment ALKOG_PICK_NV, read at import)
    free_parts: bool = False    # 13 Dec, E9: every part departs on its own with probability dev (so objects depart in 0-3
                                # parts); multi-part kinds are trained, except a held2 share never met (no release stream)
    contrast: float = 0.5       # chance of the same-shape contrast
    typical_alone: bool = False # E6C: a typical target without the contrast has no other object of its shape (the noun alone is enough)
    odd0: float = 0.3           # chance of each foil in the nursery
    odd1: float = 0.9           # ... after school
    value_foil: bool = True
    p_category: float = 0.0     # share of episodes that are category requests
    sees_map: bool = False      # the speaker sees the map; the adults say only what the map needs
    speaker_map: str = 'real'   # with sees_map: 'real' (the listener's map) or 'imagined' (another map drawn for the
                                # same target by the same rules; the adults describe against it; kind requests only)
    p_relation: float = 0.0     # share of episodes that are relation requests
    number: float = 0.0         # share of objects that come as two or three
    freq_share: float = 0.0     # share of kind requests that go to the 5 frequent two-part kinds
    grammar: str = 'part_value'  # adults: 'part_value' (part word + value word) or 'value' (one word per value)
    vocab: int = 0              # 0: the grammar's symbols plus 3 spare
    max_len: int = 8
    new_noun: bool = False      # the last shape is held back (training decides when it appears)
    noun_met: int = 0           # M1c: per part, how many of the late noun's one-part variants may be MET in use
                                # (noun state 'met'); the others are never met.  0: no split
    shape_foils: int = 1        # M1c: other shapes with the target's departure on a map (lookalikes); 1 to 3
    late_nouns: int = 0         # M1d: the last k shapes are held back, each with its own state (training releases them
                                # one after another).  Not with new_noun (which is the single late noun of E4 and M1c)
    reader: str = 'last'        # M1e: how the listener reads a message: 'last' (recurrent, last state), 'attention',
                                # 'pair_sum' (hand-built reference).  See agents.py.  M1f: 'memory', 'memory_raw' (recall.py)
    kinds_seed: int = 0
    held2: float = 0.15         # share of two-part kinds never trained
    release2: float = 0.30      # share of two-part kinds released during training (the novelty stream)

    @property
    def feat(self): return self.n_shapes + NPART * NV + NCOUNT

    @property
    def n_late(self): return self.late_nouns or (1 if self.new_noun else 0)

    def words(self):
        """Symbol layout of the adults' grammar."""
        S = self.n_shapes
        if self.grammar in NOUN_GRAMMARS:                      # E10/E11: stems, then the plural forms (arapaho.py, english.py)
            G = noun_grammar(self.grammar)
            return dict(part=None, value=None, rel=None, count=None, ending=S, needed=S + G.N_EXTRA)
        if self.grammar == 'part_value': d = dict(part=S, value=S + NPART, rel=S + NPART + NV)
        elif self.grammar == 'value': d = dict(part=None, value=S, rel=S + NPART * NV)
        else: raise ValueError(f'unknown grammar {self.grammar}')
        d['count'] = d['rel'] + 1                              # count words: d['count'] + (count - 1)
        d['needed'] = d['count'] + NCOUNT - 1
        return d

    def n_vocab(self):
        need = self.words()['needed']
        if self.vocab and self.vocab < need: raise ValueError(f'vocab {self.vocab} < {need} symbols the grammar needs')
        return self.vocab or need + 3


class Kinds:
    """Prototypes, which kinds are held out, and the order in which released kinds appear."""

    def __init__(self, cfg):
        S = self.S = cfg.n_shapes
        if S < 5: raise ValueError('at least 5 shapes')
        if S > len(SHAPE_NAMES): raise ValueError(f'at most {len(SHAPE_NAMES)} shapes')
        g = torch.Generator().manual_seed(2041)
        P = torch.stack([torch.randperm(NV, generator=g) for _ in range(NPART)], 1)          # the original five shapes
        g2 = torch.Generator().manual_seed(2043 + cfg.kinds_seed)
        def clashes(Q):                                             # pairs of shapes that share prototype values in 2+ parts
            sh = (Q[:, None] == Q[None]).sum(-1); sh = sh - torch.diag(torch.diag(sh))
            return int((sh >= 2).sum()) // 2
        def grow(draw):
            """The first candidate with no clash; after 2,000 tries (only beyond 15 shapes) the one with the fewest."""
            best = None
            for _ in range(2000):
                Q = torch.cat((P, draw())); c = clashes(Q)
                if c == 0: return Q
                if best is None or c < best[0]: best = (c, Q)
            return best[1]
        while len(P) + NV <= S:                                    # blocks of five: every value typical once more
            P = grow(lambda: torch.stack([torch.randperm(NV, generator=g2) for _ in range(NPART)], 1))
        while len(P) < S:                                          # leftover shapes one at a time
            P = grow(lambda: torch.randint(NV, (1, NPART), generator=g2))
        self.proto = P                                             # [S, 3]
        self.owns = torch.zeros(S, NPART, NV, dtype=torch.bool)
        for q in range(NPART): self.owns[torch.arange(S), q, P[:, q]] = True
        # one-part departures never trained: for each part and value, one shape that does not own it
        if cfg.late_nouns and (cfg.new_noun or not 0 < cfg.late_nouns <= S - 5): raise ValueError('late_nouns: without new_noun, and at least 5 founding shapes')
        n_main = S - cfg.n_late                                    # the held-back nouns lose nothing here
        g3 = torch.Generator().manual_seed(2042 + cfg.kinds_seed)
        cap = math.ceil(NPART * NV / n_main) + (1 if cfg.late_nouns else 0)    # one spare with few founding nouns: an exact fit may not exist
        H = torch.zeros(S, NPART, NV, dtype=torch.bool)
        for q in range(NPART):
            while True:
                sigma = torch.randperm(n_main, generator=g3)[:NV]
                if (~self.owns[sigma, q, torch.arange(NV)]).all() and (H.sum((1, 2))[sigma] < cap).all(): break
            H[sigma, q, torch.arange(NV)] = True
        self.held1 = H
        # status of every kind
        self.NK = S * NV ** NPART
        k = torch.arange(self.NK); parts = self.parts_of(k); s = parts[:, 0]; v = parts[:, 1:]
        dq = v != P[s]; nd = dq.sum(1)
        held_part = (H[s[:, None], torch.arange(NPART)[None], v] & dq).any(1)
        g4 = torch.Generator().manual_seed(2044 + cfg.kinds_seed); u = torch.rand(self.NK, generator=g4)
        st = torch.full((self.NK,), INVALID)
        st[nd == 0] = TYP
        st[nd == 1] = TRAIN
        st[(nd == 2)] = TRAIN
        if cfg.free_parts:                                         # E9: two- and three-part kinds, a held2 share never met
            st[nd == 3] = TRAIN
            st[(nd >= 2) & (u < cfg.held2)] = HELD
            st[(nd >= 1) & held_part] = HELD
        else:
            st[(nd == 2) & (u < cfg.held2 + cfg.release2)] = RELEASE
            st[(nd == 2) & (u < cfg.held2)] = HELD
            st[(nd >= 1) & (nd <= 2) & held_part] = HELD
        self.status, self.ndep = st, nd
        rel = (st == RELEASE).nonzero()[:, 0]
        order = torch.full((self.NK,), -1)
        order[rel[torch.randperm(len(rel), generator=g4)]] = torch.arange(len(rel))
        self.release_order, self.n_release = order, len(rel)
        # M1c: which one-part variants of the late noun may be met in use (its own generator: nothing else moves)
        self.noun_met = torch.zeros(self.NK, dtype=torch.bool)
        if cfg.noun_met:
            if not cfg.new_noun or not 0 < cfg.noun_met < NV - 1: raise ValueError('noun_met needs new_noun and 1..3')
            g5 = torch.Generator().manual_seed(2045 + cfg.kinds_seed); sn = S - 1
            for q in range(NPART):
                vals = [v for v in range(NV) if v != int(P[sn, q])]
                for j in torch.randperm(len(vals), generator=g5)[:cfg.noun_met].tolist():
                    o = P[sn].clone(); o[q] = vals[j]
                    self.noun_met[int(((sn * NV + o[0]) * NV + o[1]) * NV + o[2])] = True
        two = ((st == TRAIN) & (nd == 2)).nonzero()[:, 0]
        if cfg.n_late: two = two[parts[two, 0] < S - cfg.n_late]
        self.frequent = two[torch.randperm(len(two), generator=g4)[:5]]

    def parts_of(self, k):
        """[..., 4] shape, top, colour, pattern of kind ids."""
        return torch.stack((k // NV ** 3, (k // NV ** 2) % NV, (k // NV) % NV, k % NV), -1)

    def name(self, obj):
        o = [int(x) for x in obj]; s = o[0]
        mods = [f'+{VALUE_NAMES[q][o[1 + q]]}' for q in range(NPART) if o[1 + q] != int(self.proto[s, q])]
        return ' '.join([SHAPE_NAMES[s]] + mods + ([COUNT_NAMES[o[4]]] if len(o) > 4 and o[4] else []))


def kind_id(O): return ((O[..., 0] * NV + O[..., 1]) * NV + O[..., 2]) * NV + O[..., 3]


class World:
    """Builds batches of episodes.  `state` (set_state) says what may appear right now."""

    def __init__(self, cfg, device='cpu', generator=None):
        self.cfg, self.device, self.g = cfg, device, generator
        if cfg.speaker_map not in ('real', 'imagined'): raise ValueError(f'speaker_map {cfg.speaker_map}')
        if cfg.speaker_map == 'imagined' and (not cfg.sees_map or cfg.p_category > 0 or cfg.p_relation > 0):
            raise ValueError("speaker_map='imagined' needs sees_map and kind requests only")
        if cfg.p_relation > 0 and cfg.n_obj != 8: raise ValueError('relation requests need 8 objects')
        if cfg.p_relation > 0 and cfg.max_len < (7 if cfg.grammar == 'part_value' else 5): raise ValueError('max_len too short for relations')
        if cfg.n_obj < 8: raise ValueError('maps need 8 objects (target, contrast and up to five foils)')
        if not 1 <= cfg.shape_foils <= 3: raise ValueError('shape_foils 1 to 3')
        if cfg.reader not in ('last', 'attention', 'pair_sum', 'memory', 'memory_raw'):
            raise ValueError("reader: 'last', 'attention', 'pair_sum', 'memory' or 'memory_raw'")
        if cfg.reader.startswith('memory') and cfg.p_relation > 0: raise ValueError('memory readers see one object at a time: no relation requests')
        if cfg.shape_foils > 1 and (cfg.two_part > 0 or cfg.number > 0): raise ValueError('shape_foils > 1 needs a one-part world without number (slots 5 and 6)')
        if cfg.values != NV:
            raise ValueError(f'world.values = {cfg.values} but this process was started with {NV} values per part: '
                             f'set ALKOG_PICK_NV={cfg.values} before Python starts')
        if NV > len(VALUE_NAMES[0]): raise ValueError(f'at most {len(VALUE_NAMES[0])} values per part')
        if cfg.grammar in NOUN_GRAMMARS:
            N_NOUNS = noun_grammar(cfg.grammar).N_NOUNS
            if cfg.n_shapes != N_NOUNS or not cfg.plural or cfg.number <= 0 or cfg.dev > 0 or cfg.p_category > 0 or cfg.p_relation > 0:
                raise ValueError(f'{cfg.grammar}: {N_NOUNS} shapes, plural with number > 0, no departures, kind requests only')
        if cfg.shape_weights and len(cfg.shape_weights) != cfg.n_shapes: raise ValueError('shape_weights: one per shape')
        if (cfg.plural or cfg.held_plural) and cfg.number <= 0: raise ValueError('plural / held_plural need number > 0')
        if cfg.free_parts and (cfg.two_part > 0 or cfg.number > 0 or cfg.p_category > 0 or cfg.p_relation > 0 or cfg.shape_foils > 2 or cfg.speaker_map != 'real'):
            raise ValueError('free_parts: kind requests only, no two_part or number, shape_foils 1 or 2 (slots 2 and 6)')
        self.K = Kinds(cfg); d = device
        self.S = cfg.n_shapes
        self.proto, self.owns, self.status = self.K.proto.to(d), self.K.owns.to(d), self.K.status.to(d)
        self.release_order, self.frequent = self.K.release_order.to(d), self.K.frequent.to(d)
        self.noun_met = self.K.noun_met.to(d)
        self.F = cfg.feat
        self.neighbours = cfg.p_relation > 0
        self.focus = None                                          # M1d: (shape, share): that share of kind requests are about that shape's variants
        self.plural_open = True                                    # E10: training closes it while the adults speak (held_plural)
        self.weights = torch.tensor(cfg.shape_weights, dtype=torch.float, device=device) if cfg.shape_weights else None
        self.held_plural = torch.zeros(cfg.n_shapes, dtype=torch.bool, device=device)
        if cfg.held_plural: self.held_plural[list(cfg.held_plural)] = True
        self.set_state()

    # ------------------------------------------------------------------ what may appear
    def set_state(self, released=0, noun='free'):
        """released: how many of the release kinds have appeared.  noun: the held-back noun is 'locked' (never
        appears), 'typical' (only its typical object), 'met' (typical and the variants in noun_met) or 'free'.
        With several late nouns: one such state per late noun (a list), or one state for all of them."""
        L = self.cfg.n_late
        if not L: noun = 'free'
        ok = (self.status == TYP) | (self.status == TRAIN) | ((self.status == RELEASE) & (self.release_order < released))
        states = [noun] * L if isinstance(noun, str) else list(noun)
        if len(states) != L: raise ValueError(f'{L} late nouns, {len(states)} states')
        for j, st in enumerate(states):
            lo = (self.S - L + j) * NV ** NPART; hi = lo + NV ** NPART
            if st == 'free': continue
            if st == 'locked': ok[lo:hi] = False
            elif st == 'typical': ok[lo:hi] &= self.status[lo:hi] == TYP
            elif st == 'met' and self.cfg.new_noun: ok[lo:hi] &= (self.status[lo:hi] == TYP) | self.noun_met[lo:hi]
            else: raise ValueError(st)
        self.allowed = ok
        self.shape_ok = ok.view(self.S, -1).any(1)                 # shapes that may appear at all
        self.shape_dep = (ok & (self.status != TYP)).view(self.S, -1).any(1)   # ... and may depart
        self.released, self.noun = released, noun

    def _rand(self, *shape): return torch.rand(*shape, generator=self.g, device=self.device)

    def _randint(self, hi, shape): return torch.randint(hi, shape, generator=self.g, device=self.device)

    def _pick(self, valid):
        """A random True column per row of valid [n, K]; has [n] says whether there was one."""
        return (self._rand(*valid.shape) + 2 * valid.float()).argmax(1), valid.any(1)

    def _ok(self, P):
        """Whether objects P [..., >=4] are kinds that may appear now."""
        return self.allowed[kind_id(P)]

    def _shape(self, n):
        """n random shapes that may appear (E10: by shape_weights)."""
        if self.weights is None: return self._pick(self.shape_ok[None].expand(n, -1))[0]
        w = self.weights * self.shape_ok.float()
        return torch.multinomial(w[None].expand(n, -1), 1, replacement=True, generator=self.g).squeeze(1)

    def _typical(self, s, count=None):
        O = torch.cat((s[:, None], self.proto[s], torch.zeros(len(s), 1, dtype=torch.long, device=self.device)), 1)
        if count is not None: O[:, 4] = count
        return O

    def _other_shape(self, avoid):
        """A shape that may appear and is none of avoid [n, k]."""
        ok = self.shape_ok[None].expand(len(avoid), -1).clone()
        ok.scatter_(1, avoid, False)
        return self._pick(ok)[0]

    def sample(self, dev, two, shape=None, pool=None, max_dep=2):
        """[n, 5] objects that may appear: the prototype of a random (or given) shape, departing with probability
        dev [n] in one part, or with probability two [n] of those in two.  pool [n, NK] (optional) restricts the
        kinds further.  Kinds that may not appear are redrawn; what is left after 30 tries becomes typical."""
        n, d = len(dev), self.device
        r = torch.arange(n, device=d)
        def draw():
            s = self._shape(n) if shape is None else shape
            O = self._typical(s)
            if self.cfg.free_parts and max_dep >= 2:                   # E9: every part departs on its own with probability dev
                for q in range(NPART):
                    vq = (self.proto[s, q] + 1 + self._randint(NV - 1, (n,))) % NV
                    O[:, 1 + q] = torch.where(self._rand(n) < dev, vq, O[:, 1 + q])
                return O
            go = self._rand(n) < dev
            q1 = self._randint(NPART, (n,)); q2 = (q1 + 1 + self._randint(NPART - 1, (n,))) % NPART
            v1 = (self.proto[s, q1] + 1 + self._randint(NV - 1, (n,))) % NV
            v2 = (self.proto[s, q2] + 1 + self._randint(NV - 1, (n,))) % NV
            O[r, 1 + q1] = torch.where(go, v1, O[r, 1 + q1])
            both = go & (self._rand(n) < two) if max_dep >= 2 else torch.zeros_like(go)
            O[r, 1 + q2] = torch.where(both, v2, O[r, 1 + q2])
            return O
        def good(O):
            ok = self._ok(O)
            if pool is not None: ok &= pool[r, kind_id(O)]
            return ok
        O = draw()
        for _ in range(30):
            bad = ~good(O)
            if not bad.any(): break
            O = torch.where(bad[:, None], draw(), O)
        bad = ~good(O)
        if bad.any():
            s = O[:, 0] if shape is not None else self._shape(n)
            O = torch.where(bad[:, None], self._typical(s), O)
        if self.cfg.number > 0:
            many = self._rand(n) < self.cfg.number
            O[:, 4] = torch.where(many, 1 + self._randint(NCOUNT - 1, (n,)), O[:, 4])
            if not self.plural_open: O[:, 4] = torch.where(self.held_plural[O[:, 0]], 0, O[:, 4])   # E10: not yet met as many
        return O

    # ------------------------------------------------------------------ features
    def features(self, O):
        """[..., F] one-hot shape, parts and count."""
        f = torch.nn.functional.one_hot
        return torch.cat([f(O[..., 0], self.S)] + [f(O[..., 1 + q], NV) for q in range(NPART)] + [f(O[..., 4], NCOUNT)], -1).float()

    # ------------------------------------------------------------------ maps
    def _value_foil(self, X, q):
        """X [n, 5] with part q [n] changed to another value that is not the prototype's and may appear."""
        n = len(X); r = torch.arange(n, device=self.device)
        C = X[:, None].expand(n, NV, 5).clone()
        C[r, :, 1 + q] = torch.arange(NV, device=self.device)[None].expand(n, -1)
        vals = torch.arange(NV, device=self.device)[None]
        valid = (vals != X[r, 1 + q][:, None]) & (vals != self.proto[X[:, 0], q][:, None]) & self._ok(C)
        i, has = self._pick(valid)
        return C[r, i], has

    def build_kind(self, T, dev, two, odd, all_foils=False, no_contrast=False):
        """Maps for kind requests.  T [B, 5] targets.  Returns objs [B, n, 5], roles [B, n] (slot 0 is the target;
        not yet shuffled)."""
        cfg, B, d, n = self.cfg, len(T), self.device, self.cfg.n_obj
        r = torch.arange(B, device=d)
        s = T[:, 0]; Tp = T[:, 1:4]; cnt = T[:, 4]
        dq = Tp != self.proto[s]; nd = dq.sum(1)
        q1 = dq.long().argmax(1); q2 = NPART - 1 - dq.flip(1).long().argmax(1)            # first and last departing part
        objs = [T] + [self.sample(dev, two) for _ in range(n - 1)]
        roles = [torch.full((B,), R_TARGET, device=d)] + [torch.full((B,), R_OTHER, device=d) for _ in range(n - 1)]
        use = lambda p: torch.ones(B, dtype=torch.bool, device=d) if all_foils else self._rand(B) < p
        def put(slot, F, on, role):
            role = role if torch.is_tensor(role) else torch.full((B,), role, device=d)
            objs[slot] = torch.where(on[:, None], F, objs[slot]); roles[slot] = torch.where(on, role, roles[slot])
        # 1 contrast: the typical version if the target departs; a one-part departure of the shape if it is typical
        C_dep = self.sample(torch.ones(B, device=d), torch.zeros(B, device=d), shape=s, max_dep=1)
        C_dep[:, 4] = cnt
        isdep = (C_dep[:, 1:4] != self.proto[s]).any(1)
        C = torch.where((nd == 0)[:, None], C_dep, self._typical(s, cnt))
        put(1, C, use(cfg.contrast) & ((nd > 0) | (isdep & (dev > 0))) & ~((nd == 0) & no_contrast), R_CONTRAST)      # no departures before the learner meets them
        # (no_contrast, E6C battery: a typical target gets no contrast; with typical_alone the noun alone is then enough)
        dep = nd > 0
        if cfg.free_parts:
            return self._free_foils(T, objs, roles, put, use, odd, dev, two, s, Tp, dq, nd, q1, cnt)
        # 2 shape foil: another shape departing the same way
        base = self.proto[None].expand(B, self.S, NPART).clone()
        base = torch.where(dq[:, None, :], Tp[:, None, :], base)
        differs = ((self.proto[None] != Tp[:, None, :]) | ~dq[:, None, :]).all(-1)          # a real departure for that shape
        FS = torch.cat((torch.arange(self.S, device=d)[None, :, None].expand(B, -1, 1), base, cnt[:, None, None].expand(B, self.S, 1)), -1)
        valid = differs & self._ok(FS) & (torch.arange(self.S, device=d)[None] != s[:, None])
        i, has = self._pick(valid)
        put(2, FS[r, i], dep & has & use(odd), R_SHAPE)
        if cfg.shape_foils > 1:                                    # more lookalikes: other shapes again, in slots 5 and 6
            taken = torch.zeros_like(valid); taken[r, i] = True
            for slot in (5, 6)[:cfg.shape_foils - 1]:
                j, has2 = self._pick(valid & ~taken)
                put(slot, FS[r, j], dep & has2 & use(odd), R_SHAPE); taken[r, j] = True
        # 3 and 4: one-part target: the shape departing in another part (3) and with another value (4);
        #          two-part target: the shape with only the first departure (3) and only the second (4)
        cand = self._typical(s, cnt)[:, None, None].expand(B, NPART, NV, 5).clone()
        qs = torch.arange(NPART, device=d)[None, :, None]; vs = torch.arange(NV, device=d)[None, None, :]
        for q in range(NPART): cand[:, q, :, 1 + q] = torch.arange(NV, device=d)[None]
        valid = (qs != q1[:, None, None]) & (vs != self.proto[s][:, :, None]) & self._ok(cand)
        i, has_o = self._pick(valid.flatten(1))
        other_part = cand.flatten(1, 2)[r, i]
        only1 = self._typical(s, cnt); only1[r, 1 + q1] = Tp[r, q1]
        only2 = self._typical(s, cnt); only2[r, 1 + q2] = Tp[r, q2]
        vf1, has_v1 = self._value_foil(T, q1)
        A = torch.where((nd == 1)[:, None], other_part, only1)
        put(3, A, dep & torch.where(nd == 1, has_o, self._ok(only1)) & use(odd), R_PARTA)
        Bf = torch.where((nd == 1)[:, None], vf1, only2)
        on_b = torch.where(nd == 1, has_v1 & cfg.value_foil, self._ok(only2))
        put(4, Bf, dep & on_b & use(odd), torch.where(nd == 1, R_VALUE, R_PARTB))
        # 5 two-part target: the same shape and parts, another value in the second
        if cfg.value_foil:
            vf2, has_v2 = self._value_foil(T, q2)
            put(5, vf2, (nd == 2) & has_v2 & use(odd), R_VALUE)
        # 7 (two-part worlds only, added 7 December) two-part target: another two-part object of the shape that shares
        #   the SECOND departing value and departs differently elsewhere.  Without it, "noun + second modifier" read as
        #   "the most unusual one with that value" was enough on every map, and the agents dropped the first
        #   modifier (E2 first build).  The value foil (slot 5) already shares the first value.
        if cfg.two_part > 0:
            cs = self._typical(s, cnt)[:, None, None].expand(B, NPART, NV, 5).clone()
            cs[r, :, :, 1 + q2] = Tp[r, q2][:, None, None]
            for q in range(NPART): cs[:, q, :, 1 + q] = torch.where((q2 == q)[:, None], cs[:, q, :, 1 + q], torch.arange(NV, device=d)[None])
            vb = Tp[r, q1][:, None, None]
            valid = (qs != q2[:, None, None]) & (vs != self.proto[s][:, :, None]) & ~((qs == q1[:, None, None]) & (vs == vb)) & self._ok(cs)
            i, has_s = self._pick(valid.flatten(1))
            put(7, cs.flatten(1, 2)[r, i], (nd == 2) & has_s & use(odd), R_SHARE)
        # 6 count foil: the same object, another count
        if cfg.number > 0:
            Cf = T.clone(); Cf[:, 4] = (cnt + 1 + self._randint(NCOUNT - 1, (B,))) % NCOUNT
            on = use(odd)
            if cfg.plural:                                             # E10: the other number (one <-> more than one)
                Cf[:, 4] = torch.where(cnt > 0, 0, 1 + self._randint(NCOUNT - 1, (B,)))
                if not self.plural_open: on = on & ~((cnt == 0) & self.held_plural[s])
            put(6, Cf, on, R_COUNT)
        return self._finish(T, objs, roles, dev, two, s, nd)

    def _finish(self, T, objs, roles, dev, two, s, nd):
        """The end of a kind map: no second copy of the target; typical_alone."""
        cfg, B, n = self.cfg, len(T), self.cfg.n_obj
        objs = torch.stack(objs, 1); roles = torch.stack(roles, 1)
        # never a second copy of the target (E10 plural: nor the target in another plural count)
        same = (objs[:, 1:] == T[:, None]).all(-1)
        if cfg.plural: same = (objs[:, 1:, :4] == T[:, None, :4]).all(-1) & ((objs[:, 1:, 4] > 0) == (T[:, None, 4] > 0))
        if same.any():
            alt = self._typical(self._other_shape(s[:, None]))[:, None].expand(-1, n - 1, -1)
            objs[:, 1:] = torch.where(same[..., None], alt, objs[:, 1:])
            roles[:, 1:] = torch.where(same, torch.full_like(roles[:, 1:], R_OTHER), roles[:, 1:])
        if cfg.typical_alone:                                          # E6C: two kinds of typical scene, half each (contrast 0.5):
            alone = (nd == 0) & (roles[:, 1] != R_CONTRAST)            # with the same shape departing, or with no other of its shape
            for k in range(1, n):
                bad = alone & (objs[:, k, 0] == s)
                for _ in range(30):
                    if not bad.any(): break
                    R = self.sample(dev, two)
                    objs[:, k] = torch.where(bad[:, None], R, objs[:, k]); bad = bad & (objs[:, k, 0] == s)
                if bad.any(): objs[:, k] = torch.where(bad[:, None], self._typical(self._other_shape(s[:, None])), objs[:, k])
        return objs, roles

    def _free_foils(self, T, objs, roles, put, use, odd, dev, two, s, Tp, dq, nd, q1, cnt):
        """E9 (free_parts) maps after the contrast (slot 1): lookalikes in slots 2 (and 6 with shape_foils 2): other shapes
        with every departure of the target; one-part target: the shape departing in another part (3) and the value foil
        (4), as in the one-part world; multi-part target: for each departing part, in slots 3, 4, 5 in part order, the
        target with that part changed: half the time to another unusual value (value foil), half back to the usual value
        (part foil), so every departing value must be said."""
        cfg, B, d, n = self.cfg, len(T), self.device, self.cfg.n_obj
        r = torch.arange(B, device=d); dep = nd > 0
        base = torch.where(dq[:, None, :], Tp[:, None, :], self.proto[None].expand(B, self.S, NPART))
        differs = ((self.proto[None] != Tp[:, None, :]) | ~dq[:, None, :]).all(-1)
        FS = torch.cat((torch.arange(self.S, device=d)[None, :, None].expand(B, -1, 1), base, cnt[:, None, None].expand(B, self.S, 1)), -1)
        valid = differs & self._ok(FS) & (torch.arange(self.S, device=d)[None] != s[:, None])
        for slot in (2, 6)[:cfg.shape_foils]:
            i, has = self._pick(valid); put(slot, FS[r, i], dep & has & use(odd), R_SHAPE); valid = valid.clone(); valid[r, i] = False
        one = nd == 1
        cand = self._typical(s, cnt)[:, None, None].expand(B, NPART, NV, 5).clone()
        qs = torch.arange(NPART, device=d)[None, :, None]; vs = torch.arange(NV, device=d)[None, None, :]
        for q in range(NPART): cand[:, q, :, 1 + q] = torch.arange(NV, device=d)[None]
        ok = (qs != q1[:, None, None]) & (vs != self.proto[s][:, :, None]) & self._ok(cand)
        i, has_o = self._pick(ok.flatten(1))
        put(3, cand.flatten(1, 2)[r, i], one & has_o & use(odd), R_PARTA)
        vf, has_v = self._value_foil(T, q1)
        put(4, vf, one & has_v & cfg.value_foil & use(odd), R_VALUE)
        for q in range(NPART):                                         # multi-part targets: a foil per departing part
            rank = dq[:, :q].sum(1); slot_on = (nd >= 2) & dq[:, q]
            vfq, has_vq = self._value_foil(T, torch.full((B,), q, device=d))
            back = T.clone(); back[:, 1 + q] = self.proto[s, q]; has_b = self._ok(back)
            coin = self._rand(B) < 0.5
            use_v = has_vq & cfg.value_foil & (coin | ~has_b)          # the value foil, or it when going back is not allowed
            Fq = torch.where(use_v[:, None], vfq, back); ok_q = use_v | has_b
            want_v = use_v
            role = torch.where(want_v, torch.full((B,), R_VALUE, device=d), torch.full((B,), R_PARTA, device=d))
            for k_, slot in enumerate((3, 4, 5)):
                put(slot, Fq, slot_on & (rank == k_) & ok_q & use(odd), role)
        return self._finish(T, objs, roles, dev, two, s, nd)

    def build_category(self, B, dev, two, odd, all_foils=False, carrier='allowed', qv=None):
        """Maps for category requests: exactly one object has value v in part q.  carrier: which kinds may carry the
        value: 'allowed' (training) or 'held' (analysis: a one-part departure never trained).
        Returns objs, roles, q, v, has (carrier='held' may have no carrier for a value)."""
        cfg, d, n = self.cfg, self.device, self.cfg.n_obj
        r = torch.arange(B, device=d)
        q, v = (self._randint(NPART, (B,)), self._randint(NV, (B,))) if qv is None else (qv[0].to(d), qv[1].to(d))
        cand = self._typical(torch.arange(self.S, device=d))[None].expand(B, -1, -1).clone()       # [B, S, 5]
        cand[r, :, 1 + q] = v[:, None].expand(-1, self.S)
        typical = (cand[:, :, 1:4] == self.proto[None]).all(-1)
        if carrier == 'held': valid = (self.status[kind_id(cand)] == HELD) & (self.K.ndep.to(d)[kind_id(cand)] == 1)
        else: valid = self._ok(cand) & (typical | (dev > 0)[:, None])
        i, has = self._pick(valid)
        T = cand[r, i]
        if cfg.number > 0: T[:, 4] = torch.where(self._rand(B) < cfg.number, 1 + self._randint(NCOUNT - 1, (B,)), T[:, 4])
        objs = [T] + [self.sample(dev, two) for _ in range(n - 1)]
        roles = [torch.full((B,), R_TARGET, device=d)] + [torch.full((B,), R_OTHER, device=d) for _ in range(n - 1)]
        use = lambda p: torch.ones(B, dtype=torch.bool, device=d) if all_foils else self._rand(B) < p
        # the target's shape with another value in that part (so the shape alone is not enough)
        C = T[:, None].expand(B, NV, 5).clone()
        C[r, :, 1 + q] = torch.arange(NV, device=d)[None].expand(B, -1)
        valid = (torch.arange(NV, device=d)[None] != v[:, None]) & self._ok(C)
        j, has_v = self._pick(valid)
        on = has_v & use(odd)
        objs[1] = torch.where(on[:, None], C[r, j], objs[1]); roles[1] = torch.where(on, torch.full_like(roles[1], R_VALUE), roles[1])
        # a typical object with the same value number in another part (so the part word is needed)
        q2 = (q + 1 + self._randint(NPART - 1, (B,))) % NPART
        own = self.owns.permute(1, 2, 0)[q2, v] & (self.proto.T[q] != v[:, None]) & self.shape_ok[None]     # [B, S]
        k, has_c = self._pick(own)
        Cf = self._typical(k)
        on = has_c & use(odd)
        objs[2] = torch.where(on[:, None], Cf, objs[2]); roles[2] = torch.where(on, torch.full_like(roles[2], R_CONF), roles[2])
        objs = torch.stack(objs, 1); roles = torch.stack(roles, 1)
        # no other object may have the value
        clash = objs[:, 1:, :][r[:, None], torch.arange(n - 1, device=d)[None], (1 + q)[:, None]] == v[:, None]
        if clash.any():
            ok = ~self.owns.permute(1, 2, 0)[q, v] & self.shape_ok[None]                               # shapes whose prototype lacks it
            alt = torch.stack([self._typical(self._pick(ok)[0]) for _ in range(n - 1)], 1)
            objs[:, 1:] = torch.where(clash[..., None], alt, objs[:, 1:])
            roles[:, 1:] = torch.where(clash, torch.full_like(roles[:, 1:], R_OTHER), roles[:, 1:])
        return objs, roles, q, v, has

    def build_relation(self, B, dev):
        """Maps for relation requests, on a ring: X at 0, Y at 1, a second X at 3, a second Y at 5; the others are
        neither kind.  The target is the X next to a Y.  Returns objs, roles (ring order, not yet turned), X, Y."""
        d, n = self.device, self.cfg.n_obj
        zero = torch.zeros(B, device=d)
        X = self.sample(dev, zero, max_dep=1); X[:, 4] = 0
        sy = self._other_shape(X[:, :1])
        Y = self.sample(dev, zero, shape=sy, max_dep=1); Y[:, 4] = 0
        objs = [X, Y] + [None] * (n - 2); objs[3] = X.clone(); objs[5] = Y.clone()
        for j in (2, 4, 6, 7):
            Fz = self.sample(dev, zero, max_dep=1)
            clash = (Fz[:, :4] == X[:, :4]).all(1) | (Fz[:, :4] == Y[:, :4]).all(1)
            alt = self._typical(self._other_shape(torch.stack((X[:, 0], Y[:, 0]), 1)))
            objs[j] = torch.where(clash[:, None], alt, Fz)
        roles = torch.tensor([R_TARGET, R_LAND, R_OTHER, R_TWIN, R_OTHER, R_LTWIN, R_OTHER, R_OTHER], device=d)[None].expand(B, -1)
        return torch.stack(objs, 1), roles, X, Y

    # ------------------------------------------------------------------ episodes
    def episode(self, B, dev, two, odd, req=None, targets=None, pool=None, all_foils=False, carrier='allowed', qv=None, no_contrast=False):
        """A batch of episodes.  dev, two, odd: per-episode tensors [B] (or floats).  req [B]: request types
        (drawn from the config's shares if None).  targets [B, 5]: kind-request targets (analysis; they need not
        be allowed).  qv: (parts [B], values [B]) for category requests (analysis).  pool [B, NK]: kinds a kind-request target may be (the learning bottleneck).
        Returns a dict; see the keys at the end."""
        cfg, d, n = self.cfg, self.device, self.cfg.n_obj
        t = lambda x: x if torch.is_tensor(x) else torch.full((B,), float(x), device=d)
        dev, two, odd = t(dev), t(two), t(odd)
        r = torch.arange(B, device=d)
        if req is None:
            u = self._rand(B)
            req = torch.where(u < cfg.p_category, REQ_CAT, torch.where(u < cfg.p_category + cfg.p_relation, REQ_REL, REQ_KIND))
        # kind requests (built for every episode; the other types overwrite theirs)
        if targets is None:
            T = self.sample(dev, two, pool=pool)
            if self.focus is not None:                                  # M1d: the noun of the moment is talked about more
                fs, share = self.focus; f = self._rand(B) < share
                Tf = self.sample(torch.ones(B, device=d), torch.zeros(B, device=d), shape=torch.full((B,), fs, device=d), max_dep=1)
                T = torch.where(f[:, None], Tf, T)
            if cfg.freq_share > 0 and len(self.frequent):
                fr = (self._rand(B) < cfg.freq_share) & (dev >= cfg.dev) if cfg.dev > 0 else torch.zeros(B, dtype=torch.bool, device=d)
                Tf = torch.cat((self.K.parts_of(self.frequent[self._randint(len(self.frequent), (B,))]), torch.zeros(B, 1, dtype=torch.long, device=d)), 1)
                T = torch.where(fr[:, None], Tf, T)
        else: T = targets.to(d)
        objs, roles = self.build_kind(T, dev, two, odd, all_foils, no_contrast)
        land = torch.zeros_like(T); cq = torch.zeros(B, dtype=torch.long, device=d); cv = torch.zeros_like(cq)
        valid = torch.ones(B, dtype=torch.bool, device=d)
        ring = torch.zeros(B, dtype=torch.bool, device=d)
        if (req == REQ_CAT).any():
            o2, r2, q, v, has = self.build_category(B, dev, two, odd, all_foils, carrier, qv)
            m = req == REQ_CAT
            objs = torch.where(m[:, None, None], o2, objs); roles = torch.where(m[:, None], r2, roles)
            T = torch.where(m[:, None], o2[:, 0], T); cq = torch.where(m, q, cq); cv = torch.where(m, v, cv)
            valid &= ~m | has
        if (req == REQ_REL).any():
            o3, r3, X, Y = self.build_relation(B, dev)
            m = req == REQ_REL
            objs = torch.where(m[:, None, None], o3, objs); roles = torch.where(m[:, None], r3, roles)
            T = torch.where(m[:, None], X, T); land = torch.where(m[:, None], Y, land); ring = m
        # shuffle the slots; relation maps are turned and mirrored instead, which keeps who is next to whom
        perm = self._rand(B, n).argsort(1)
        turn = (torch.arange(n, device=d)[None] * torch.where(self._rand(B) < 0.5, 1, -1)[:, None] + self._randint(n, (B, 1))) % n
        perm = torch.where(ring[:, None], turn, perm)                  # new slot i holds old slot perm[i]
        objs = objs[r[:, None], perm]; roles = roles[r[:, None], perm]
        tidx = (perm == 0).long().argmax(1)
        feats = self.features(objs)                                     # [B, n, F]
        tf = self.features(T)
        if (req == REQ_CAT).any():                                      # a category speaker knows only the value
            only = torch.zeros_like(tf); only[r, self.S + NV * cq + cv] = 1
            tf = torch.where((req == REQ_CAT)[:, None], only, tf)
        lf = self.features(land) * (req == REQ_REL)[:, None]
        spk_in = torch.cat((tf, lf, torch.nn.functional.one_hot(req, 3).float()), -1)
        map_mask = torch.zeros(B, n, dtype=torch.bool, device=d)
        if cfg.sees_map: map_mask = torch.arange(n, device=d)[None] != tidx[:, None]
        out = {}
        if cfg.speaker_map == 'imagined':                              # the speaker sees another map for the same target
            so, _ = self.build_kind(T, dev, two, odd, all_foils)
            p2 = self._rand(B, n).argsort(1); so = so[r[:, None], p2]; stidx = (p2 == 0).long().argmax(1)
            spk_feats, map_mask = self.features(so), torch.arange(n, device=d)[None] != stidx[:, None]
            out = dict(spk_objs=so, spk_tidx=stidx)
        else: spk_feats = feats
        lis_in = feats
        if self.neighbours:
            lis_in = torch.cat((feats, feats.roll(1, 1), feats.roll(-1, 1)), -1)
        return dict(objs=objs, roles=roles, tidx=tidx, req=req, T=T, land=land, cq=cq, cv=cv, valid=valid,
                    spk_in=spk_in, map_feats=spk_feats, map_mask=map_mask, lis_in=lis_in, **out)

    @property
    def spk_dim(self): return 2 * self.F + 3

    @property
    def lis_dim(self): return self.F * (3 if self.neighbours else 1)
