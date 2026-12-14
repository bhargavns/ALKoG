# %% [markdown]
# # ALKoG, part 1: the pick game, from scratch
#
# This notebook rebuilds the final working version of the pick game: the community that invented, with no teachers, a
# shared vocabulary that lasted through a full turnover of its members (runs E7 and E8, 12-13 Dec 2026). Every
# piece is written out here in plain PyTorch, small enough to read, with the settings of the runs that worked.
# Part 2 (`02_grid.ipynb`) puts the same community on a grid where the listener must walk and fetch.
#
# Where the full project differs from this notebook, the cell says so, and names the file in the repository
# (`foraging/pick/...`). The repository holds every variant tried along the way; this notebook holds only the final
# one.
#
# **How to read it.** Section 1 is what we set out to do and how each part is met; section 1b is how we got here and
# why each piece exists. Sections 2-8 build the world, the agents, the rewards, the life cycle and one training update,
# with a diagram for each. Sections 9-11 are how the language was tested, run on the logs of the real runs. The real runs
# trained on a GPU (about 3 hours for the pick game, 10 for the grid); section 10 only starts training for 25 updates to
# show it runs.

# %% [markdown]
# ## 1. What we set out to do, and how each part is met
#
# | Objective | How it is met (implementation) | Result (one seed each) |
# |---|---|---|
# | **A real language emerges with no teachers.** | No scripted speakers at all (`adults = 'none'`). Founders start silent and learn to talk only through the game's reward. | Words appear by ~1,000 updates; understanding 0.97-0.99. |
# | **Words persist.** | Meaning lives in a *memory store* of understood episodes (sec. 5.2), not in weights tied to symbols; a *slow store* anchors each thought to what the words have long meant (sec. 5.3); a *phrase memory* makes speakers reuse what they heard understood (sec. 5.4). | The same word for each of 8 shapes at every check from update 1,800 to 3,550 (E7); 6 of 8 two-symbol names unchanged 1,500-3,560 on the grid (E8). |
# | **Words are shared by the whole community, not private.** | Limited capacity (the user's principle): a cost per symbol, inside the reward and inside each thought (sec. 6); a store that fades and keeps only 1.5% of what it hears (sec. 5.2); many agents, so private codes multiply what everyone must remember (sec. 2). | One name per shape, no clashes from update 2,200 on (E7, 10 agents); agreement 0.80. Controls: symbol cost is what makes agents agree at all; the number of agents is what gives one tidy name per shape. |
# | **The language is passed on.** | A life cycle (sec. 7): nursery, school, adulthood; the oldest agent is replaced every `turnover` updates; newborns imitate adult agents and hear only half of the variants in their nursery (a bottleneck). | Every founder replaced; the words outlive them all; newborns match the elders 0.6-0.8 by age ~1,100. |
# | **Compositional words: parts that recombine.** | A world of prototypes with variants (sec. 3); scenes whose foils make each detail necessary (sec. 3.4); a listener that reads each word and each word pair as *evidence about features* (shape, top, colour, pattern), never as a symbol id (sec. 5.2). | Words for 6-10 of the 15 part values, said whenever a part takes that value, on every shape, including objects never met and shapes that arrived later; they too outlive the founders (sec. 9.3). |
# | **Generalization to the never met.** | One-part variants held out of training for every part and value (sec. 3.2); late shapes arriving during the run (sec. 7.3). | Never-met objects understood 0.94-0.96 (E7, E8); value words are said on them. |
# | **New words for new things.** | Six late shapes arrive one by one (from update 1,600); nobody names them. | Understood 0.97-1.00 once arrived. On the grid (E8) 4 of the 5 late shapes that arrived got a name of their own (said 0.95-1.00); the fifth borrowed an old one. |
# | **Grounded in action.** | Part 2: the listener must walk a 15 x 15 grid and pick the object up. | Same language on the grid (E8). |
#
# **Still open.** Words for the remaining 5-9 part values (the next experiment makes whole objects too many to name,
# so only parts can be learned; see the write-up). The bare noun is dropped as a goal: people also say more than needed
# whenever a variant is possible. The self and abstraction come after the language.

# %% [markdown]
# ## 1b. How we got here
#
# The idea behind the project: categorisation is the heart of the hard problem. A word is a category kept because it
# is useful or frequent; what is too rare to earn a word gets a description built from parts (five coins with one
# pushed aside). The path: categories become words; words combine into descriptions; terms for "you", "me", "here";
# a scene that includes the speaker. The rule: **structure must come from the world** (what the agents need, know and
# who they talk to), never be built into the networks.
#
# ![How we got here](figures/d6_history.png)
#
# Every piece of the final design is there because something before it failed. The decisions, in the order they were
# made:
#
# | Decision | Why (what happened without it) | Where it lives |
# |---|---|---|
# | No slots or roles in any network | Mid-November: compositional codes appeared only when the network supplied word slots; that is structure we built, not structure that emerged. | every network here |
# | Objects as **prototypes and departures** | The user's insight (4 Dec): nobody says "green leaf"; a word names the usual form, a modifier names what departs from it. | `World`, sec. 3 |
# | **Foils** in every scene; the speaker **sees the scene** | Diagnosis (6 Dec): a kind always got the same message, so nothing separated "red" from "red cup". Each foil makes one detail necessary. | `World.scene`, sec. 3.4 |
# | A **life**: nursery, school, adulthood, turnover | The user's life-cycle idea: knowledge must carry across generations; a nursery with free mistakes lets reading be learned before guessing is punished. | `Schedule`, sec. 7 |
# | Wrong cost and symbol cost **ramped in after the nursery** | Village post-mortem (5-6 Dec): a cost on a skill before it exists teaches avoiding it; forgiveness kept forever lets search replace reading. | `Schedule.wrong`, `symbol` |
# | The **pick game** (no walking) to study language | 7 Dec: the grid was holding the listeners back (unseen kinds read 0.26-0.48 on the grid, 0.83 without). | this notebook |
# | A **thinking speaker** | 7 Dec: listeners composed, speakers did not. Checking candidates with its own listener lets a speaker say what would be understood. | `think`, sec. 5.5 |
# | A **phrase memory** feeding the thought | Speakers should reuse what they heard work, not invent from scratch each time. | `PhraseMemory`, sec. 5.4 |
# | **Meaning as recollection**: a listener that reads a store, never a weight per word | 8-9 Dec: listeners with word-tied weights misread new nouns and drifted; with a store, new nouns were understood on arrival (0.94-0.97). | `MemoryListener`, sec. 5.2 |
# | A **slow store** anchoring the thought | 9-10 Dec: without it the language drifted whenever the teachers were away; with it, 15/15 taught value words held. | `anchor_score`, sec. 5.3 |
# | **No teachers** | 11 Dec (E5M): taking the scripted adults away is the real test of emergence. Agents made private codes and understood each other anyway (agreement 0.05-0.11). | `adults = 'none'` |
# | **Limited capacity**: a symbol cost inside the thought, a small fading store, many agents | The user's reframing (11 Dec): private lingos work in a game, but are uneconomical for minds with limited memory; what costs is the number of confusing relationships (A says X in context Z). E7 (12 Dec): one lasting word per shape. Controls: the symbol cost makes agents agree at all; 10 agents rather than 5 give one tidy name per shape. | `Cfg`, sec. 2 and 6 |
# | *Not kept*: partner models (E6), a critical period (E7) | Partner models stayed copies of the agent itself; freezing adult listeners changed nothing (the words were set before the first freeze). | - |
# | **Decide, then fetch** on the grid | 12 Dec (E8, first build): a forager paid only for the right object, seeing beliefs that meant nothing, ignored them; no word could gain a meaning. | part 2 |

# %% [markdown]
# ### The system at a glance
#
# ![One update of the community](figures/d1_community.png)

# %%
import math, json, time, itertools, collections
from dataclasses import dataclass, field, replace
import torch
from torch import nn
from torch.distributions import Categorical

torch.set_num_threads(4)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# %% [markdown]
# ## 2. The settings of the runs that worked
#
# These are E7's settings (`foraging/pick/experiments.py`, `E7 no_critical`), with 10 agents. E8 (the grid) uses 12
# agents and turnover 188. Every number below is explained where it is used.

# %%
@dataclass
class Cfg:
    # ---- the world (sec. 3)
    n_shapes: int = 14          # 8 founding shapes + 6 that arrive late
    late_nouns: int = 6
    n_obj: int = 8              # objects in a scene
    dev: float = 0.3            # share of objects that depart from their prototype (in one part)
    contrast: float = 0.5       # chance a scene holds the same shape in its other form (typical vs departing)
    typical_alone: bool = True  # a typical target with no contrast has no other object of its shape
    odd0: float = 0.3           # chance of each foil in the nursery ...
    odd1: float = 0.6           # ... and after school
    vocab: int = 28             # symbols 0..27; 28 is STOP
    max_len: int = 8
    # ---- the community and its life cycle (sec. 7)
    agents: int = 10
    turnover: int = 225         # one agent replaced every 225 updates: a life of 2,250
    bottleneck: float = 0.5     # a newborn's nursery is about every typical object and half of the variants
    proto_only: int = 100       # nursery: typical objects only ...
    ramp: int = 400             # ... then variants ramp in ...
    nursery_extra: int = 400    # ... then more nursery
    school_len: int = 400       # school: mistakes start to cost, foils become common
    new_noun_at: int = 1600     # the late shapes arrive one every noun_cycle updates
    noun_cycle: int = 400
    naming_len: int = 100       # a late shape appears only in its typical form for its first 100 updates
    noun_focus: float = 0.1     # share of targets about the shape of the moment
    # ---- rewards and penalties (sec. 6)
    wrong_cost: float = 0.5     # a wrong pick costs 0.5 (ramped in over school)
    symbol_cost: float = 0.02   # every symbol costs 0.02 (ramped in after the nursery)
    cost_ramp: int = 400
    # ---- learning
    B: int = 4096               # episodes per update
    updates: int = 3550
    lr: float = 3e-4
    epochs: int = 3
    chunks: int = 2
    ent_listen: float = 0.01
    ent_speak: float = 0.01
    explore: float = 3.0        # the listener's entropy bonus is 3x in its nursery
    imitate: float = 1.0        # weight of learning to say what adult agents say (newborns)
    habit: float = 1.0          # weight of learning to say one's own understood thoughts
    # ---- memory (sec. 5)
    recall_half_life: int = 20  # the listener's store fades with a half-life of 20 updates ...
    recall_keep: float = 0.015  # ... and keeps 1.5% of the episodes it understood
    anchor: float = 0.1         # weight of the slow store in a thought
    anchor_half_life: int = 500
    anchor_keep: float = 0.015
    memory_half_life: int = 500 # the phrase memory
    # ---- the thought (sec. 5.5)
    think_k: int = 16           # speaker samples considered
    think_top: int = 16         # phrase-memory strings considered (the speaker's likeliest)
    think_len: int = 3          # longest phrase-memory string
    think_cap: int = 4000
    think_refresh: int = 10     # rebuild the phrase tree every 10 updates
    think_cost: float = 0.02    # cost per symbol inside a thought's score
    think_beta: float = 0.0     # weight of the speaker's own log-probability in a thought (0 in the final runs)
    seed: int = 0

    @property
    def nursery_len(self): return self.proto_only + self.ramp + self.nursery_extra   # 900

    @property
    def adult_age(self): return self.nursery_len + self.school_len                     # 1,300

# %% [markdown]
# ## 3. The world
#
# ### 3.1 Objects: shapes with prototypes
#
# An object is `(shape, top, colour, pattern)`. There are 14 shapes; each of the three parts has 5 values:
#
# * top: bare, cap, spike, leaf, horn
# * colour: red, blue, yellow, green, white
# * pattern: plain, striped, spotted, checked, dotted
#
# Every shape has a **prototype**: its usual top, colour and pattern. An object is either typical (its prototype) or
# departs from it in **one** part (with probability `dev`, ramped up during the nursery). The prototypes are built in
# blocks of five shapes so that every value is some shape's usual value, and no two shapes share two or more usual
# values (so shapes do not look alike by accident). (`world.py`, `Kinds`.)

# %%
NV, NPART = 5, 3
PART_NAMES = ('top', 'colour', 'pattern')
VALUE_NAMES = (('bare', 'cap', 'spike', 'leaf', 'horn'), ('red', 'blue', 'yellow', 'green', 'white'),
               ('plain', 'striped', 'spotted', 'checked', 'dotted'))
SHAPE_NAMES = ('block', 'ball', 'cone', 'ring', 'cup', 'bowl', 'star', 'drum', 'bell', 'box', 'vase', 'coin',
               'shape12', 'shape13', 'shape14', 'shape15')


def make_prototypes(S, seed=2041, seed2=2043):
    """[S, 3] the usual top, colour and pattern of each shape (the repository's exact construction)."""
    def clashes(Q):                                     # pairs of shapes sharing 2+ usual values
        sh = (Q[:, None] == Q[None]).sum(-1); sh.fill_diagonal_(0)
        return int((sh >= 2).sum()) // 2
    g = torch.Generator().manual_seed(seed)
    P = torch.stack([torch.randperm(NV, generator=g) for _ in range(NPART)], 1)        # the first five shapes
    g2 = torch.Generator().manual_seed(seed2)
    def grow(draw):                                     # the first candidate with no clash
        best = None
        for _ in range(2000):
            Q = torch.cat((P, draw())); c = clashes(Q)
            if c == 0: return Q
            if best is None or c < best[0]: best = (c, Q)
        return best[1]
    while len(P) + NV <= S:                             # blocks of five: every value usual once more
        P = grow(lambda: torch.stack([torch.randperm(NV, generator=g2) for _ in range(NPART)], 1))
    while len(P) < S:                                   # leftover shapes one at a time
        P = grow(lambda: torch.randint(NV, (1, NPART), generator=g2))
    return P


PROTO = make_prototypes(14)
for s in range(8): print(f'{SHAPE_NAMES[s]:6s}', [VALUE_NAMES[q][int(PROTO[s, q])] for q in range(NPART)])

# %% [markdown]
# ### 3.2 Which objects may appear: never-met variants and late shapes
#
# * **Held-out variants** (a test of generalization): for every part and every value, one founding shape that does not
#   usually have that value never shows it in training. Fifteen one-part variants are never met; the battery asks about
#   them (sec. 9).
# * **Late shapes**: the last 6 shapes are *locked* at first. Shape `j` arrives at `new_noun_at + j * noun_cycle`: for
#   `naming_len` updates only its typical form appears, then all its variants. Nobody names it; the agents must.
# * **The bottleneck**: a newborn in its nursery meets only the objects in its *heard* set (every typical object and
#   half of the variants). After the nursery it meets everything.

# %%
def make_held(proto, n_found, seed=2042):
    """[S, 3, NV] bool: one-part variants never met in training (one founding shape per part and value)."""
    S = len(proto); g = torch.Generator().manual_seed(seed)
    H = torch.zeros(S, NPART, NV, dtype=torch.bool)
    cap = math.ceil(NPART * NV / n_found) + 1
    for q in range(NPART):
        while True:
            sig = torch.randperm(n_found, generator=g)[:NV]                     # shape sig[v] loses value v in part q
            if all(proto[sig[v], q] != v for v in range(NV)) and (H.sum((1, 2))[sig] < cap).all(): break
        H[sig, q, torch.arange(NV)] = True
    return H


def kind_id(O): return ((O[..., 0] * NV + O[..., 1]) * NV + O[..., 2]) * NV + O[..., 3]


ROLES = ('target', 'contrast', 'lookalike', 'part_foil', 'value_foil', 'other')     # what each slot of a scene is
R_TARGET, R_CONTRAST, R_LOOK, R_PART, R_VALUE, R_OTHER = range(6)

# %% [markdown]
# ### 3.3 Scenes
#
# One episode: a scene of 8 objects in random slots; the speaker knows which one is the target and sees the whole
# scene; the listener sees the 8 objects and must pick the target from the speaker's message.
#
# ### 3.4 Foils: why every detail matters
#
# A scene is not random. Its other objects are **foils** chosen so that each detail of the target is needed to pick it
# out (`world.py`, `build_kind`). With the target departing in part `q` to value `v`:
#
# | slot | foil | what it forces the speaker to say |
# |---|---|---|
# | 1 | **contrast**: the same shape, typical (for a typical target: the same shape departing) | that it departs, and how |
# | 2, 5, 6 | **lookalikes**: other shapes with the same departure (`q = v`) | the shape |
# | 3 | **part foil**: the same shape departing in another part | which part |
# | 4 | **value foil**: the same shape, the same part, another value | which value |
#
# ![A scene and its foils](figures/d2_scene.png)
#
# Each foil appears with probability `odd` (0.3 in the nursery rising to 0.6 by the end of school); the contrast with
# probability 0.5. With `typical_alone`, a typical target without a contrast has no other object of its shape at all,
# so its shape's name alone would be enough. The remaining slots hold random objects. A scene never holds a second
# copy of the target.

# %%
class World:
    def __init__(self, c, device='cpu', seed=0):
        self.c, self.dev = c, device
        self.S = S = c.n_shapes; self.F = S + NPART * NV                   # features: one-hot shape + one-hot per part
        self.g = torch.Generator(device=device).manual_seed(1000 + seed)
        self.proto = make_prototypes(S).to(device)
        self.n_found = S - c.late_nouns
        self.held = make_held(self.proto.cpu(), self.n_found).to(device)
        self.NK = S * NV ** NPART
        self.set_state(['locked'] * c.late_nouns)

    # ---- what may appear now
    def set_state(self, late):
        """late: one state per late shape: 'locked', 'typical' or 'free'."""
        st = torch.full((self.S,), 2, device=self.dev)                     # 2 free, 1 typical only, 0 locked
        for j, x in enumerate(late): st[self.n_found + j] = {'locked': 0, 'typical': 1, 'free': 2}[x]
        self.state = st; self.shape_ok = st > 0

    def allowed(self, O):
        s = O[..., 0]; typ = (O[..., 1:] == self.proto[s]).all(-1)
        dq = O[..., 1:] != self.proto[s]
        held = (self.held[s[..., None], torch.arange(NPART, device=self.dev), O[..., 1:]] & dq).any(-1)
        st = self.state[s]
        return ((st == 2) & ~held) | ((st >= 1) & typ)

    def _rand(self, *shape): return torch.rand(*shape, generator=self.g, device=self.dev)
    def _randint(self, hi, shape): return torch.randint(hi, shape, generator=self.g, device=self.dev)
    def _pick(self, valid):                                                # a random True column per row
        return (self._rand(*valid.shape) + 2 * valid.float()).argmax(1), valid.any(1)

    def typical(self, s): return torch.cat((s[:, None], self.proto[s]), 1)

    def sample(self, dev, shape=None, pool=None):
        """[n, 4] objects that may appear: a prototype departing with probability dev [n] in one random part."""
        n = len(dev); r = torch.arange(n, device=self.dev)
        def draw():
            s = self._pick(self.shape_ok[None].expand(n, -1))[0] if shape is None else shape
            O = self.typical(s)
            go = self._rand(n) < dev
            q = self._randint(NPART, (n,)); v = (self.proto[s, q] + 1 + self._randint(NV - 1, (n,))) % NV
            O[r, 1 + q] = torch.where(go, v, O[r, 1 + q]); return O
        def good(O):
            ok = self.allowed(O)
            return ok if pool is None else ok & pool[r, kind_id(O)]
        O = draw()
        for _ in range(30):
            bad = ~good(O)
            if not bad.any(): break
            O = torch.where(bad[:, None], draw(), O)
        bad = ~good(O)
        if bad.any():
            s = O[:, 0] if shape is not None else self._pick(self.shape_ok[None].expand(n, -1))[0]
            O = torch.where(bad[:, None], self.typical(s), O)
        return O

    def features(self, O):
        oh = nn.functional.one_hot
        return torch.cat([oh(O[..., 0], self.S)] + [oh(O[..., 1 + q], NV) for q in range(NPART)], -1).float()

    # ---- scenes
    def scene(self, T, dev, odd, all_foils=False):
        """T [B, 4] targets -> objs [B, n, 4], roles [B, n] (slot 0 the target, before shuffling)."""
        c, B, d, n = self.c, len(T), self.dev, self.c.n_obj
        r = torch.arange(B, device=d); s = T[:, 0]
        dq = T[:, 1:] != self.proto[s]; dep = dq.any(1)
        q = dq.long().argmax(1); v = T[r, 1 + q]
        objs = [T] + [self.sample(dev) for _ in range(n - 1)]
        roles = [torch.full((B,), R_TARGET, device=d)] + [torch.full((B,), R_OTHER, device=d) for _ in range(n - 1)]
        use = lambda p: torch.ones(B, dtype=torch.bool, device=d) if all_foils else self._rand(B) < p
        def put(slot, Fo, on, role):
            objs[slot] = torch.where(on[:, None], Fo, objs[slot]); roles[slot] = torch.where(on, torch.full_like(roles[slot], role), roles[slot])
        # 1 contrast
        Cdep = self.sample(torch.ones(B, device=d), shape=s)
        isdep = (Cdep[:, 1:] != self.proto[s]).any(1)
        C = torch.where(dep[:, None], self.typical(s), Cdep)
        put(1, C, use(c.contrast) & (dep | (isdep & (dev > 0))), R_CONTRAST)
        # 2, 5, 6 lookalikes: other shapes departing the same way
        FS = self.proto[None].expand(B, -1, -1).clone()                      # [B, S, 3]
        FS[r, :, q] = v[:, None]
        FS = torch.cat((torch.arange(self.S, device=d)[None, :, None].expand(B, -1, 1), FS), -1)
        valid = (self.proto[None, :, :].expand(B, -1, -1)[r, :, q] != v[:, None]) & self.allowed(FS) & \
                (torch.arange(self.S, device=d)[None] != s[:, None])
        for slot in (2, 5, 6):
            i, has = self._pick(valid); put(slot, FS[r, i], dep & has & use(odd), R_LOOK); valid[r, i] = False
        # 3 part foil: the same shape departing in another part
        cand = self.typical(s)[:, None, None].expand(B, NPART, NV, 4).clone()
        for qq in range(NPART): cand[:, qq, :, 1 + qq] = torch.arange(NV, device=d)[None]
        qs = torch.arange(NPART, device=d)[None, :, None]; vs = torch.arange(NV, device=d)[None, None, :]
        ok = (qs != q[:, None, None]) & (vs != self.proto[s][:, :, None]) & self.allowed(cand)
        i, has = self._pick(ok.flatten(1)); put(3, cand.flatten(1, 2)[r, i], dep & has & use(odd), R_PART)
        # 4 value foil: the same shape and part, another unusual value
        VF = T[:, None].expand(B, NV, 4).clone(); VF[r, :, 1 + q] = torch.arange(NV, device=d)[None]
        ok = (vs[0] != v[:, None]) & (vs[0] != self.proto[s, q][:, None]) & self.allowed(VF)
        i, has = self._pick(ok); put(4, VF[r, i], dep & has & use(odd), R_VALUE)
        objs = torch.stack(objs, 1); roles = torch.stack(roles, 1)
        same = (objs[:, 1:] == T[:, None]).all(-1)                             # never a second copy of the target
        if same.any():
            alt = self.typical(self._other_shape(s))[:, None].expand(-1, n - 1, -1)
            objs[:, 1:] = torch.where(same[..., None], alt, objs[:, 1:]); roles[:, 1:] = torch.where(same, R_OTHER, roles[:, 1:])
        if c.typical_alone:                                                    # a typical target alone of its shape
            alone = ~dep & ~((objs[:, 1, 0] == s) & (objs[:, 1, 1:] != self.proto[s]).any(1))
            for k in range(1, n):
                bad = alone & (objs[:, k, 0] == s)
                for _ in range(30):
                    if not bad.any(): break
                    objs[:, k] = torch.where(bad[:, None], self.sample(dev), objs[:, k]); bad = bad & (objs[:, k, 0] == s)
                if bad.any(): objs[:, k] = torch.where(bad[:, None], self.typical(self._other_shape(s)), objs[:, k])
        return objs, roles

    def _other_shape(self, s):
        ok = self.shape_ok[None].expand(len(s), -1).clone(); ok[torch.arange(len(s), device=self.dev), s] = False
        return self._pick(ok)[0]

    def episode(self, B, dev, odd, pool=None, targets=None, all_foils=False, focus=None):
        """A batch of episodes. dev, odd [B] (by each listener's age); pool [B, NK] the bottleneck."""
        d, n = self.dev, self.c.n_obj; r = torch.arange(B, device=d)
        T = self.sample(dev, pool=pool) if targets is None else targets
        if focus is not None and targets is None:                              # the late shape of the moment
            f = self._rand(B) < self.c.noun_focus
            Tf = self.sample(torch.ones(B, device=d), shape=torch.full((B,), focus, device=d), pool=pool)
            T = torch.where(f[:, None], Tf, T)
        objs, roles = self.scene(T, dev, odd, all_foils)
        perm = self._rand(B, n).argsort(1)                                     # shuffle: position says nothing
        objs, roles = objs[r[:, None], perm], roles[r[:, None], perm]; tidx = (perm == 0).long().argmax(1)
        feats = self.features(objs)
        return dict(objs=objs, roles=roles, T=T, tidx=tidx, lis_in=feats, spk_in=self.features(T), map_feats=feats,
                    map_mask=torch.arange(n, device=d)[None] != tidx[:, None])


W = World(Cfg())
W.set_state(['free'] * 6)
ep = W.episode(3, torch.full((3,), 1.0), torch.full((3,), 1.0), all_foils=True)
name = lambda o: SHAPE_NAMES[o[0]] + ''.join(f' +{VALUE_NAMES[q][o[1+q]]}' for q in range(NPART) if o[1+q] != int(W.proto[o[0], q]))
for b in range(3):
    print('target:', name(ep['T'][b].tolist()), '| scene:', [name(o) for o in ep['objs'][b].tolist()])

# %% [markdown]
# ## 4. Messages
#
# A message is up to 8 symbols from 28, then STOP (symbol 28). Nothing in the game gives a symbol a meaning: not the
# world, not the networks. Every symbol is the same to the agents at the start.

# %% [markdown]
# ## 5. The agents
#
# Every agent has a **speaker** (a network), a **listener** (a small network that reads a memory store), a **slow store**,
# and a **phrase memory**. One agent speaks per update; all the others listen.
#
# ![One agent](figures/d3_agent.png)
#
# ### 5.1 The speaker
#
# A recurrent decoder (`agents.py`, `Speaker`). It knows the target's features, and sees the other objects in the scene
# (each object's features and the target's go through a small network; the results are summed, so order does not
# matter). It then emits symbols one by one from a GRU, until STOP or 8 symbols.

# %%
def mlp(i, h, o): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.ReLU())


class Speaker(nn.Module):
    def __init__(self, F, vocab, max_len, hid=128, emb=32):
        super().__init__()
        self.vocab, self.max_len = vocab, max_len
        self.know = mlp(F, hid, hid)                           # the target
        self.other = mlp(2 * F, 64, 64)                        # each other object, beside the target
        self.join = mlp(hid + 64, hid, hid)
        self.embedding = nn.Embedding(vocab + 2, emb)          # + STOP + BOS
        self.cell = nn.GRUCell(emb + hid, hid)
        self.out = nn.Linear(hid, vocab + 1)                   # symbols and STOP
        self.value = nn.Linear(hid, 1)

    def see(self, spk_in, map_feats, map_mask):
        n = map_feats.shape[1]
        e = self.other(torch.cat((map_feats, spk_in[:, None].expand(-1, n, -1)), -1)) * map_mask[..., None].float()
        return self.join(torch.cat((self.know(spk_in), e.sum(1)), -1))

    def forward(self, ctx, forced=None, greedy=False):
        """tokens [B, L], log P(tokens), entropy, length."""
        B, d = len(ctx), ctx.device
        h = ctx; prev = torch.full((B,), self.vocab + 1, device=d, dtype=torch.long)
        alive = torch.ones(B, device=d); lp = torch.zeros(B, device=d); ent = torch.zeros(B, device=d)
        length = torch.zeros(B, device=d); toks = []
        for t in range(self.max_len):
            h = self.cell(torch.cat((self.embedding(prev), ctx), -1), h)
            dist = Categorical(logits=self.out(h))
            tok = forced[:, t] if forced is not None else (dist.logits.argmax(-1) if greedy else dist.sample())
            tok = torch.where(alive.bool(), tok, torch.full_like(tok, self.vocab))
            lp = lp + alive * dist.log_prob(tok); ent = ent + alive * dist.entropy()
            alive = alive * (tok != self.vocab).float(); length = length + alive
            toks.append(tok); prev = tok
        return torch.stack(toks, 1), lp, ent, length

# %% [markdown]
# ### 5.2 The listener: meaning as recollection
#
# This is the heart of persistence (`recall.py`, `MemoryListener`). The listener keeps a **store** of episodes it
# understood (it picked the target): the message and the target's features. The store is just sums:
#
# * for every symbol `w`: the sum of the features of the objects it was said about, and a count;
# * for every adjacent pair of symbols `(w1, w2)`: the same;
# * over everything remembered: the same (the base rate).
#
# The store **fades** every update (half-life `recall_half_life` = 20 updates) and keeps only `recall_keep` = 1.5% of the
# understood episodes. It is small and recent: a capacity limit.
#
# Hearing a message, each *key* (a start key, every word, every adjacent pair) recalls what it brought back: per
# feature group (shape, top, colour, pattern), the share of remembered objects with each value (smoothed toward the
# base rate by a pseudo-count of 1; a key never heard brings back the average).
#
# The network then sees **only comparisons**, group by group, for each object and each key:
#
# * `close`: the recollection's share of the object's value,
# * `lift`: log(close / the same share over everything remembered),
# * `sharp`: the recollection's largest share in the group (does the key agree with itself?),
# * and per key: log(1 + uses), its kind (start / word / pair) and its position.
#
# No input says *which* symbol was said, and none gives the object's raw features. So **no weight can belong to a
# word or a shape**: the network learns how to read evidence, and all meanings live in the store. When the words in the
# community change, the store changes with them; nothing has to be unlearned. Relabelling every symbol consistently
# changes nothing (the repository's tests check this).
#
# An attention block lets an object's keys weigh each other; attention pooling gives the object's state; the score
# compares that state with the mean over all objects.

# %%
class Attend(nn.Module):
    def __init__(self, d, heads):
        super().__init__(); self.h = heads
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
    def forward(self, x, mem, mask):
        split = lambda t: t.unflatten(-1, (self.h, -1)).transpose(-2, -3)
        q, k, v = split(self.q(x)), split(self.k(mem)), split(self.v(mem))
        att = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).masked_fill(~mask[..., None, None, :], float('-inf')).softmax(-1)
        return self.o((att @ v).transpose(-2, -3).flatten(-2))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.att = nn.LayerNorm(d), nn.LayerNorm(d), Attend(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
    def forward(self, x, mem, mask):
        x = x + self.att(self.n1(x), mem, mask)
        return x + self.ff(self.n2(x))


class Store(nn.Module):
    """Sums of the features of understood episodes, per word, per adjacent pair, and over all. Used by the listener
    (fast: half-life 20) and as the slow store (half-life 500)."""
    def __init__(self, S, V):
        super().__init__()
        self.V = V; sizes = [S] + [NV] * NPART; self.slices = []; s = 0
        for n_ in sizes: self.slices.append((s, s + n_)); s += n_
        self.F = s; self.G = len(sizes)
        gm = torch.zeros(s, self.G)
        for g_, (a, b) in enumerate(self.slices): gm[a:b, g_] = 1
        self.register_buffer('gm', gm, persistent=False)
        self.register_buffer('unif', gm @ (1 / torch.tensor(sizes, dtype=torch.float)), persistent=False)
        for k, sh in (('w_sum', (V, s)), ('w_cnt', (V,)), ('p_sum', (V * V, s)), ('p_cnt', (V * V,)), ('a_sum', (s,)), ('a_cnt', ())):
            self.register_buffer(k, torch.zeros(sh))

    @torch.no_grad()
    def fade(self, f):
        for b in (self.w_sum, self.w_cnt, self.p_sum, self.p_cnt, self.a_sum, self.a_cnt): b.mul_(f)

    @torch.no_grad()
    def remember(self, tok, feats):
        if len(tok) == 0: return
        V = self.V; alive = (tok != V).long().cumprod(1).bool()
        for t in range(tok.shape[1]):
            a = alive[:, t]
            if not a.any(): break
            x = tok[a, t]; f = feats[a]; one = torch.ones(len(x), device=f.device)
            self.w_sum.index_add_(0, x, f); self.w_cnt.index_add_(0, x, one)
            if t > 0:
                k = tok[a, t - 1] * V + x
                self.p_sum.index_add_(0, k, f); self.p_cnt.index_add_(0, k, one)
        self.a_sum += feats.sum(0); self.a_cnt += len(feats)

    def base(self): return (self.a_sum + self.unif) / (self.a_cnt + 1)

    def recall(self, tok):
        """tok [..., L] -> per word and per adjacent pair: recollection [..., K, F], uses [..., K], alive [..., K]."""
        V = self.V; alive = (tok != V).long().cumprod(-1).bool(); x = tok.clamp_max(V - 1); b = self.base()
        w = (self.w_sum[x] + b) / (self.w_cnt[x] + 1)[..., None]
        pk = x[..., :-1] * V + x[..., 1:]
        p = (self.p_sum[pk] + b) / (self.p_cnt[pk] + 1)[..., None]
        return torch.cat((w, p), -2), torch.cat((self.w_cnt[x], self.p_cnt[pk]), -1), torch.cat((alive, alive[..., 1:]), -1)


class MemoryListener(nn.Module):
    def __init__(self, S, V, L, d=64, heads=4):
        super().__init__()
        self.V, self.L = V, L
        self.store = Store(S, V); G = self.store.G
        self.inp = nn.Sequential(nn.Linear(3 * G + 4 + L, d), nn.ReLU(), nn.Linear(d, d))
        self.block = Block(d, heads)
        self.pool_norm = nn.LayerNorm(d); self.pool_q = nn.Parameter(torch.randn(d) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.score = nn.Sequential(nn.Linear(2 * d, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))

    def keys(self, tok):
        st = self.store; M, Lt = tok.shape; d = tok.device
        R, cnt, alive = st.recall(tok)                                         # words then pairs
        base = st.base()
        R = torch.cat((base.expand(M, 1, -1), R), 1)                           # + the start key
        cnt = torch.cat((torch.zeros(M, 1, device=d), cnt), 1)
        mask = torch.cat((torch.ones(M, 1, dtype=torch.bool, device=d), alive), 1)
        K = R.shape[1]
        kind = torch.zeros(M, K, 3, device=d); kind[:, 0, 0] = 1; kind[:, 1:1 + Lt, 1] = 1; kind[:, 1 + Lt:, 2] = 1
        pos = torch.zeros(M, K, self.L, device=d); t = torch.arange(Lt, device=d)
        pos[:, 1:1 + Lt] = nn.functional.one_hot(t, self.L).float()[None]
        if Lt > 1: pos[:, 1 + Lt:] = nn.functional.one_hot(t[1:], self.L).float()[None]
        kf = torch.cat((torch.log1p(cnt)[..., None], kind, pos), -1)
        sharp = torch.stack([R[..., a:b].max(-1).values for a, b in st.slices], -1)
        return R, kf, sharp, mask

    def forward(self, O, tok):
        """O [B, n, F] the objects; tok [B, L] -> logits [B, n], value [B]."""
        n_ = int((tok != self.V).long().cumprod(1).sum(1).max().item()) if len(tok) else 1
        R, kf, sharp, mask = self.keys(tok[:, :max(n_, 1)])
        st = self.store
        close = torch.stack([O[..., a:b] @ R[..., a:b].transpose(-1, -2) for a, b in st.slices], -1)   # [B, n, K, G]
        bc = (O * st.base()) @ st.gm
        lift = torch.log(close + 1e-4) - torch.log(bc[..., None, :] + 1e-4)
        sk = torch.cat((sharp, kf), -1)[:, None].expand(-1, O.shape[1], -1, -1)
        h = self.inp(torch.cat((close, lift, sk), -1))                                                  # [B, n, K, d]
        m = mask[:, None]
        h = self.block(h, h, m)
        a = ((self.pool_norm(h) @ self.pool_q) / math.sqrt(h.shape[-1])).masked_fill(~m, float('-inf')).softmax(-1)
        h = self.norm((a[..., None] * h).sum(-2)); pooled = h.mean(-2)
        logits = self.score(torch.cat((h, pooled[:, None].expand_as(h)), -1)).squeeze(-1)
        return logits, self.value(pooled).squeeze(-1)

# %% [markdown]
# ### 5.3 The slow store: an anchor for thoughts
#
# The same sums with a long half-life (500 updates), kept beside the listener (`recall.py`, `SlowStore`). No network
# reads it. Before speaking, an agent asks it: *do these words, as they have long been used, fit this target?*
#
# For each feature group, the best lift any word or pair of the candidate gives the target's value, summed over groups:
#
# `anchor(m, target) = sum over groups g of  max over keys k of  log(<f_g(target), R_k,g> + 1e-4) - log(<f_g(target), base_g> + 1e-4)`
#
# A key never remembered brings back the average (lift 0). The right noun lifts the shape; a wrong one does not. This
# pulls each thought toward the community's long-standing words, which is what stops slow drift.

# %%
@torch.no_grad()
def anchor_score(store, tok, tf):
    """store: a Store; tok [e, K, L] candidates per episode; tf [e, F] targets -> [e, K]."""
    R, _, mask = store.recall(tok)                                             # [e, K, Kk, F]
    base = store.base(); tot = torch.zeros(tok.shape[:2], device=tok.device)
    for a, b in store.slices:
        close = (R[..., a:b] * tf[:, None, None, a:b]).sum(-1)                 # the recollection's share of the target's value
        bc = (base[a:b] * tf[:, a:b]).sum(-1)[:, None, None]
        lift = (torch.log(close + 1e-4) - torch.log(bc + 1e-4)).masked_fill(~mask, float('-inf')).max(-1).values
        tot += torch.where(torch.isfinite(lift), lift, torch.zeros_like(lift))
    return tot

# %% [markdown]
# ### 5.4 The phrase memory
#
# Every agent counts the first symbols and the adjacent pairs of the messages it heard *and understood* (`think.py`,
# `PhraseMemory`), fading with a half-life of 500 updates. A first symbol is *heard* when it is at least 1% of all first
# symbols; a pair `(x, y)` when it is at least 2% of what follows `x`. Its candidates are a tree: every string of up to
# 3 symbols that starts with a heard first symbol and continues by heard pairs (with `open_first`, any heard first
# symbol may take what follows some heard first symbol). It knows nothing of nouns or values: just what was said and
# worked.

# %%
class PhraseMemory:
    def __init__(self, V, device, half_life=500, min_first=0.01, min_pair=0.02):
        self.V = V; self.first = torch.zeros(V, device=device); self.pairs = torch.zeros(V, V, device=device)
        self.decay = 0.5 ** (1 / half_life); self.min_first, self.min_pair = min_first, min_pair

    def reset(self): self.first.zero_(); self.pairs.zero_()

    @torch.no_grad()
    def hear(self, tok, ok):
        self.first.mul_(self.decay); self.pairs.mul_(self.decay)
        if not ok.any(): return
        t = tok[ok]; V = self.V; alive = (t != V).long().cumprod(1).bool()
        self.first += torch.bincount(t[:, 0][alive[:, 0]], minlength=V)[:V].float()
        both = alive[:, :-1] & alive[:, 1:]
        self.pairs += torch.bincount(t[:, :-1][both] * V + t[:, 1:][both], minlength=V * V)[:V * V].view(V, V).float()

    @torch.no_grad()
    def tree(self, max_len, L, cap=4000):
        """Candidate strings [M, L] (STOP-padded), or None."""
        V = self.V; tf = self.first.sum()
        if tf <= 0: return None
        first = (self.first >= self.min_first * tf).nonzero()[:, 0].tolist()
        cond = self.pairs / self.pairs.sum(1, keepdim=True).clamp_min(1e-9)
        nxt = [((cond[x] >= self.min_pair) & (self.pairs[x] > 0)).nonzero()[:, 0].tolist() for x in range(V)]
        pool = sorted({y for x in first for y in nxt[x]})                      # open_first: what follows any heard first symbol
        strings, layer = [], [(f,) for f in first]
        for dpt in range(1, max_len + 1):
            strings += layer
            if dpt == max_len or len(strings) >= cap: break
            layer = [m + (y,) for m in layer for y in (pool if dpt == 1 else nxt[m[-1]])][:cap - len(strings)]
            if not layer: break
        tok = torch.full((len(strings), L), V, dtype=torch.long)
        for i, m in enumerate(strings): tok[i, :len(m)] = torch.tensor(m)
        return tok.to(self.first.device)

# %% [markdown]
# ### 5.5 The thought: choosing what to say
#
# From the end of its nursery, an agent always thinks before it speaks (`think.py`, `think`). Candidates: its speaker's
# greedy message, 16 samples, and the 16 phrase-memory strings its own speaker finds likeliest. Each candidate `m` gets a
# score:
#
# `score(m) = log P(own listener picks the target | m)  +  beta * log P(own speaker says m)  -  think_cost * length(m)  +  anchor * slowstore(m, target)`
#
# with beta = 0, think_cost = 0.02 and anchor = 0.1. It says the best.
#
# ![The thought](figures/d4_thought.png)
# In plain words: *say what I would understand
# myself, using words the community has long used for this, and keep it short.* The thought has no gradient; the
# speaker learns to say its understood thoughts directly through the *habit* loss (sec. 6).
#
# (The repository scores all tree strings with one GRU step per tree node, sharing prefixes; here each is scored
# separately, which is slower but gives the same numbers.)

# %%
class Agent(nn.Module):
    def __init__(self, world, c):
        super().__init__()
        self.speaker = Speaker(world.F, c.vocab, c.max_len)
        self.listener = MemoryListener(world.S, c.vocab, c.max_len)

    def speak(self, ep, idx=None, forced=None, greedy=False):
        s = (lambda x: x) if idx is None else (lambda x: x[idx])
        ctx = self.speaker.see(s(ep['spk_in']), s(ep['map_feats']), s(ep['map_mask']))
        tok, lp, ent, ln = self.speaker(ctx, forced=forced, greedy=greedy)
        return tok, lp, ent, ln, self.speaker.value(ctx).squeeze(-1)


@torch.no_grad()
def think(agent, slow, ep, idx, tree, c, chunk=512):
    out = []
    for ix in idx.split(chunk):
        spk_in, mf, mm, lis_in, tidx = ep['spk_in'][ix], ep['map_feats'][ix], ep['map_mask'][ix], ep['lis_in'][ix], ep['tidx'][ix]
        e = len(ix); sp = agent.speaker; L = c.max_len; V = c.vocab
        ctx = sp.see(spk_in, mf, mm)
        C = torch.stack([sp(ctx, greedy=True)[0]] + [sp(ctx)[0] for _ in range(c.think_k)], 1)        # [e, k+1, L]
        if tree is not None and len(tree):
            M = len(tree)
            lp = sp(ctx[:, None].expand(-1, M, -1).reshape(e * M, -1), forced=tree[None].expand(e, -1, -1).reshape(e * M, L))[1].view(e, M)
            top = lp.topk(min(c.think_top, M), 1).indices
            C = torch.cat((C, tree[top]), 1)                                                            # + the likeliest heard phrases
        K = C.shape[1]
        lis = agent.listener(lis_in[:, None].expand(-1, K, -1, -1).reshape(e * K, *lis_in.shape[1:]), C.view(e * K, L))[0]
        lis = lis.log_softmax(-1).view(e, K, -1).gather(2, tidx[:, None, None].expand(-1, K, 1)).squeeze(2)
        length = (C != V).long().cumprod(2).sum(2).float()
        score = lis - c.think_cost * length
        if c.think_beta: score = score + c.think_beta * sp(ctx[:, None].expand(-1, K, -1).reshape(e * K, -1), forced=C.view(e * K, L))[1].view(e, K)
        if c.anchor and slow is not None: score = score + c.anchor * anchor_score(slow, C, spk_in)
        out.append(C[torch.arange(e, device=C.device), score.argmax(1)])
    return torch.cat(out)

# %% [markdown]
# ## 6. Rewards and penalties
#
# Each episode: the listener samples a pick from its softmax.
#
# `r = right - wrong_cost * (1 - right) - symbol_cost * length`
#
# * **right**: +1 for the target.
# * **wrong**: -0.5, but only after the nursery: the cost ramps from 0 to 0.5 over school (mistakes are free while
#   young).
# * **symbol cost**: -0.02 per symbol, ramped in over the 400 updates after the founders' nursery. This is the economy
#   pressure; with 0.001 instead, five agents never agreed (control E7 five_cost).
#
# The speaker and the listener get the same reward. Learning (`train.py`):
#
# * **PPO** for the speaker (on episodes where it sampled its message, i.e. in its nursery: after that it always thinks)
#   and for each listener, with clipped ratios (0.2), advantages normalized per update (each listener separately), value
#   losses (weight 0.5), 3 epochs over 2 chunks, Adam (lr 3e-4), gradients clipped at 0.5.
# * **Entropy bonuses**: speaker 0.01, decaying to 0.001 over the run; listener 0.01, three times larger in its nursery.
# * **Habit** (weight 1): the speaker raises the log-probability of its thoughts that were understood.
# * **Imitation** (weight 1 in the nursery, fading to 0 over school): every young agent raises the log-probability of
#   what an *adult agent* said in this update (newborns learn the community's words). The founders have no adults to
#   imitate; they learn from the game alone.

# %%
def clip_loss(lp, lp_old, adv, mask, eps=0.2):
    ratio = (lp - lp_old).clamp(-20, 20).exp()
    l = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
    return torch.where(mask > 0, l * mask, torch.zeros_like(l)).sum() / mask.sum().clamp_min(1)


def norm(adv, mask):
    if not mask.any(): return torch.zeros_like(adv)
    n = mask.sum().clamp_min(1); m = (adv * mask).sum() / n
    return (adv - m) / ((((adv - m) ** 2 * mask).sum() / n).sqrt() + 1e-8)

# %% [markdown]
# ## 7. A life: nursery, school, adulthood, and turnover
#
# ![A life, and the run](figures/d5_life.png)
#
# Every agent's experience depends on its **age** (updates since it was born):
#
# | stage | ages | what changes |
# |---|---|---|
# | nursery | 0-900 | typical objects only for 100 updates, then variants ramp in over 400; mistakes free; exploration x3; foils at 0.3; imitates adults |
# | school | 900-1,300 | wrong cost and foils ramp up; imitation fades; it starts to speak (and think) |
# | adult | 1,300+ | the full rules; it teaches by speaking |
#
# **Who speaks**: in each update one agent in school or adult (round robin); everyone else listens, each playing an
# equal share of the batch. Each listener's episodes are built for *its* age (its own dev, foil chance, wrong cost).
#
# **Turnover**: from update 1,300 (when the founders become adults), every `turnover` updates the oldest agent is
# replaced by a newborn: new networks, empty stores, empty phrase memory, a new *heard* set (the bottleneck). In 3,550
# updates every founder is gone.
#
# **Late shapes**: shape j arrives at 1,600 + 400 j: typical-only for 100 updates, then free. From its arrival 10% of
# targets are about it.

# %%
class Schedule:
    def __init__(self, c): self.c = c
    def stage(self, a): return 0 if a < self.c.nursery_len else (1 if a < self.c.adult_age else 2)
    def school(self, a): return min(1.0, max(0.0, (a - self.c.nursery_len) / self.c.school_len))
    def dev(self, a): return self.c.dev * min(1.0, max(0.0, (a - self.c.proto_only) / self.c.ramp))
    def odd(self, a): return self.c.odd0 + self.school(a) * (self.c.odd1 - self.c.odd0)
    def wrong(self, a): return self.c.wrong_cost * self.school(a)
    def explore(self, a): return self.c.explore if a < self.c.nursery_len else 1.0
    def symbol(self, u): return self.c.symbol_cost * min(1.0, max(0.0, (u - self.c.nursery_len) / self.c.cost_ramp))
    def imitate(self, a):
        st = self.stage(a); return self.c.imitate if st == 0 else (self.c.imitate * (1 - self.school(a)) if st == 1 else 0.0)
    def late(self, u):
        """(state of each late shape, index of the shape of the moment or None)."""
        c = self.c; t = [u - c.new_noun_at - j * c.noun_cycle for j in range(c.late_nouns)]
        states = ['locked' if x < 0 else 'typical' if x < c.naming_len else 'free' for x in t]
        now = max([j for j, x in enumerate(t) if x >= 0], default=None)
        return states, now


def heard_mask(world, share, seed):
    g = torch.Generator().manual_seed(7000 + seed)
    k = torch.arange(world.NK); s = k // NV ** 3
    parts = torch.stack(((k // NV ** 2) % NV, (k // NV) % NV, k % NV), 1)
    typ = (parts == world.proto.cpu()[s]).all(1)
    return ((torch.rand(world.NK, generator=g) < share) | typ).to(world.dev)

# %% [markdown]
# ## 8. One training update
#
# Everything above, in order. The `fetch` argument is how the listener's choice becomes an action in the world: in the
# pick game the choice *is* the action. Part 2 replaces it with walking on a grid.
#
# 1. Turnover: replace the oldest agent if it is time.
# 2. Choose the speaker; split the batch among the listeners; build each listener's episodes for its age.
# 3. The speaker speaks (samples in its nursery, thinks after).
# 4. Each listener reads the message with its store and samples a pick; `fetch` turns the pick into what was picked up.
# 5. Rewards; phrase memories hear what was understood.
# 6. PPO epochs: speaker, habit, listeners, imitation.
# 7. After the epochs: the stores fade and remember (so the update was learned with the store it was played with).

# %%
def pick_fetch(state, ep, choice, listeners, owner):
    """The pick game: the object picked is the one chosen. Returns (picked [B], hit [B], extra_loss_fn or None)."""
    return choice, torch.ones_like(choice, dtype=torch.bool), None


class Community:
    def __init__(self, c, device=DEVICE, fetch=pick_fetch, on_newborn=None):
        torch.manual_seed(c.seed)
        self.c, self.d, self.fetch, self.on_newborn = c, device, fetch, on_newborn
        self.world = World(c, device, c.seed); self.sch = Schedule(c); N = c.agents
        self.agents = [Agent(self.world, c).to(device) for _ in range(N)]
        self.opts = [torch.optim.Adam(a.parameters(), lr=c.lr) for a in self.agents]
        self.slow = [Store(self.world.S, c.vocab).to(device) for _ in range(N)]
        self.mems = [PhraseMemory(c.vocab, device, c.memory_half_life) for _ in range(N)]
        self.trees, self.tree_at = [None] * N, [-10 ** 9] * N
        self.birth = [0] * N; self.born = N
        self.heard = [None] * N                                                # founders hear everything
        self.u = 0; self.log = []

    def tree(self, i):
        if self.u - self.tree_at[i] >= self.c.think_refresh:
            self.trees[i] = self.mems[i].tree(self.c.think_len, self.c.max_len, self.c.think_cap); self.tree_at[i] = self.u
        return self.trees[i]

    def newborn(self, slot):
        c, d = self.c, self.d
        self.agents[slot] = Agent(self.world, c).to(d); self.opts[slot] = torch.optim.Adam(self.agents[slot].parameters(), lr=c.lr)
        self.slow[slot] = Store(self.world.S, c.vocab).to(d); self.mems[slot].reset()
        self.trees[slot], self.tree_at[slot] = None, -10 ** 9
        self.birth[slot] = self.u; self.heard[slot] = heard_mask(self.world, c.bottleneck, c.seed * 1000 + self.born); self.born += 1
        if self.on_newborn: self.on_newborn(self, slot)

    def step(self):
        c, d, u, sch, N = self.c, self.d, self.u, self.sch, self.c.agents
        # 1 turnover
        T0 = c.adult_age
        if c.turnover and u >= T0 and (u - T0) % c.turnover == 0: self.newborn(((u - T0) // c.turnover) % N)
        age = [u - b for b in self.birth]; stage = [sch.stage(a) for a in age]
        # 2 who speaks; the episodes
        can = [i for i in range(N) if stage[i] >= 1] or list(range(N))
        spk = can[u % len(can)]; listeners = [j for j in range(N) if j != spk]; M = len(listeners)
        B = c.B; owner = torch.arange(B, device=d) * M // B
        per = lambda f: torch.tensor([f(age[j]) for j in listeners], device=d, dtype=torch.float)[owner]
        dev_b, odd_b, wrong_b, expl_b = per(sch.dev), per(sch.odd), per(sch.wrong), per(sch.explore)
        states, now = sch.late(u); self.world.set_state(states)
        focus = self.world.n_found + now if now is not None else None
        pool = None
        if any(self.heard[j] is not None and stage[j] == 0 for j in listeners):
            allk = torch.ones(self.world.NK, dtype=torch.bool, device=d)
            pool = torch.stack([self.heard[j] if (self.heard[j] is not None and stage[j] == 0) else allk for j in listeners])[owner]
        ep = self.world.episode(B, dev_b, odd_b, pool=pool, focus=focus)
        cost = sch.symbol(u)
        with torch.no_grad():
            # 3 the speaker
            tok, lp_old, _, _, v_old = self.agents[spk].speak(ep)
            thought = torch.zeros(B, dtype=torch.bool, device=d)
            if age[spk] >= c.nursery_len:
                ix = torch.arange(B, device=d)
                tok[ix] = think(self.agents[spk], self.slow[spk], ep, ix, self.tree(spk), c); thought[ix] = True
            length = (tok != c.vocab).long().cumprod(1).sum(1).float()
            teach = torch.full((B,), stage[spk] == 2, dtype=torch.bool, device=d)   # an adult agent's words are taught
            # 4 the listeners choose
            choice = torch.zeros(B, dtype=torch.long, device=d); lp_ch = torch.zeros(B, device=d); vl_old = torch.zeros(B, device=d)
            fit = torch.zeros(B, c.n_obj, device=d)
            for m, j in enumerate(listeners):
                sl = owner == m
                logits, v = self.agents[j].listener(ep['lis_in'][sl], tok[sl])
                dist = Categorical(logits=logits); a = dist.sample()
                choice[sl] = a; lp_ch[sl] = dist.log_prob(a); vl_old[sl] = v; fit[sl] = logits.softmax(-1)
            picked, hit, extra = self.fetch(self, ep, choice, listeners, owner)
            # 5 rewards
            right = (picked == ep['tidx']).float()
            r = right - wrong_b * (1 - right) - cost * length
            learned = (~thought).float()
            adv_s = norm(r - v_old, learned)
            adv_l = torch.zeros(B, device=d)
            for m in range(M):
                sl = owner == m; adv_l[sl] = norm(r[sl] - vl_old[sl], hit[sl].float())
            for m, j in enumerate(listeners): self.mems[j].hear(tok[owner == m], (right > 0)[owner == m])
            self.mems[spk].hear(tok[:0], torch.zeros(0, dtype=torch.bool, device=d))
            habit_w = (thought & (right > 0)).float()
            w_im = [sch.imitate(a) for a in age]
            tkind = kind_id(ep['T'])
        # 6 the epochs
        kt = c.ent_speak * max(0.1, 1 - u / c.updates)
        for _ in range(c.epochs):
            for idx in torch.randperm(B, device=d).chunk(c.chunks):
                loss = torch.zeros((), device=d)
                _, lp, ent, _, v = self.agents[spk].speak(ep, idx, forced=tok[idx]); lm = learned[idx]
                loss = loss + clip_loss(lp, lp_old[idx], adv_s[idx], lm) - kt * (ent * lm).sum() / lm.sum().clamp_min(1) \
                    + 0.5 * ((v - r[idx]) ** 2).mean()
                hw = habit_w[idx]
                if (hw > 0).any():
                    ix = idx[hw > 0]
                    loss = loss - c.habit * self.agents[spk].speak(ep, ix, forced=tok[ix])[1].sum() / len(ix)
                for m, j in enumerate(listeners):
                    ix = idx[owner[idx] == m]
                    if len(ix) == 0: continue
                    logits, v = self.agents[j].listener(ep['lis_in'][ix], tok[ix]); dist = Categorical(logits=logits)
                    loss = loss + clip_loss(dist.log_prob(choice[ix]), lp_ch[ix], adv_l[ix], hit[ix].float()) \
                        - c.ent_listen * (expl_b[ix] * dist.entropy()).mean() + 0.5 * ((v - r[ix]) ** 2).mean()
                    if extra is not None: loss = loss + extra(j, m, ix)
                for i in range(N):                                         # imitation: say what adult agents say
                    if w_im[i] <= 0 or i == spk: continue
                    tm = teach[idx]
                    if self.heard[i] is not None and stage[i] == 0: tm = tm & self.heard[i][tkind[idx]]
                    if not tm.any(): continue
                    ix = idx[tm]; loss = loss - w_im[i] * self.agents[i].speak(ep, ix, forced=tok[ix])[1].mean()
                for o in self.opts: o.zero_grad()
                if hasattr(self, 'optF'): [o.zero_grad() for o in self.optF]
                loss.backward()
                for a in self.agents: nn.utils.clip_grad_norm_(a.parameters(), 0.5)
                for o in self.opts: o.step()
                if hasattr(self, 'optF'):
                    for f in self.foragers: nn.utils.clip_grad_norm_(f.parameters(), 0.5)
                    for o in self.optF: o.step()
        # 7 the stores fade and remember the understood episodes (a small share)
        with torch.no_grad():
            for stores, hl, keep in (([a.listener.store for a in self.agents], c.recall_half_life, c.recall_keep), (self.slow, c.anchor_half_life, c.anchor_keep)):
                for s_ in stores: s_.fade(0.5 ** (1 / hl))
                ok = (right > 0) & (torch.rand(B, device=d) < keep)
                for m, j in enumerate(listeners):
                    sl = ((owner == m) & ok).nonzero()[:, 0]
                    stores[j].remember(tok[sl], ep['lis_in'][sl, ep['tidx'][sl]])
        self.log.append(dict(update=u + 1, right=float(right.mean()), length=float(length.mean()), thought=float(thought.float().mean()),
                             fetched=float(hit.float().mean()), chosen_right=float((choice == ep['tidx']).float().mean())))
        self.u += 1

# %% [markdown]
# ## 9. The battery: a fixed set of scenes to test the language on
#
# During a run the language is tested every 100 updates on a fixed **battery** (`measure.py`, `Battery`): the same
# objects and scenes every time, all foils on, so numbers are comparable over time. The pools:
#
# * `typical`: every founding shape in its usual form;
# * `train`: one-part variants that appear in training;
# * `held`: the 15 one-part variants never met in training;
# * `late`: the variants of late shapes that have arrived.
#
# Every agent says what it would say (its thought once past its nursery; its speaker's greedy message before), and
# every other agent, as a listener, picks (greedily) from each message; also from *silence*, the blocked control. The
# tests themselves are in section 11.

# %%
@torch.no_grad()
def battery(com, n_train=48):
    w, c, d = com.world, com.c, com.d
    vs = []
    for s in range(w.S):
        if not w.shape_ok[s] or w.state[s] < 2: continue
        for q in range(NPART):
            for v in range(NV):
                if v == int(w.proto[s, q]): continue
                o = w.proto[s].clone(); o[q] = v; vs.append(torch.cat((torch.tensor([s], device=d), o)))
    vs = torch.stack(vs)
    held = w.held[vs[:, :1], torch.arange(NPART, device=d).expand(len(vs), -1), vs[:, 1:]].any(1)
    late = vs[:, 0] >= w.n_found
    g = torch.Generator().manual_seed(5); tr = vs[~held & ~late]; tr = tr[torch.randperm(len(tr), generator=g)[:n_train]]
    typ = w.typical(torch.arange(w.n_found, device=d))
    T = torch.cat((typ, tr, vs[held], vs[late]))
    pool = ['typical'] * len(typ) + ['train'] * len(tr) + ['held'] * int(held.sum()) + ['late'] * int(late.sum())
    B = len(T); w.g.manual_seed(12345)                                     # the same scenes at every check
    ep = w.episode(B, torch.full((B,), c.dev, device=d), torch.ones(B, device=d), targets=T, all_foils=True)
    N = len(com.agents); ix = torch.arange(B, device=d)
    said = [think(a, com.slow[i], ep, ix, com.tree(i), c) if com.u - com.birth[i] >= c.nursery_len else a.speak(ep, greedy=True)[0]
            for i, a in enumerate(com.agents)]
    silence = torch.full_like(said[0], c.vocab)
    picks = {(i, j): com.agents[j].listener(ep['lis_in'], said[i])[0].argmax(-1).cpu() for i in range(N) for j in range(N) if i != j}
    blocked = {j: com.agents[j].listener(ep['lis_in'], silence)[0].argmax(-1).cpu() for j in range(N)}
    return dict(T=T.cpu(), pool=pool, tidx=ep['tidx'].cpu(), roles=ep['roles'].cpu(), picks=picks, blocked=blocked,
                phrases=[[tuple(x for x in m.tolist() if x != c.vocab) for m in sd] for sd in said],
                ages=[com.u - b for b in com.birth], update=com.u)


# %% [markdown]
# ## 10. Starting training
#
# The real runs trained on a GPU: E7 with B = 4,096, 10 agents and 3,550 updates in about 3 hours on an RTX 4060 Ti
# (`python -m foraging.pick.run E7 --seeds 0 --only no_critical` in the repository). Their results are read from their
# logs in section 11.6. Here the community is built at full design and trained for 25 updates with a small batch, to
# show every piece running: speaking, the life stages and the battery. (`FULL = True` gives the real settings.)

# %%
FULL = False
SMALL = dict(B=256, agents=5, updates=25, proto_only=2, ramp=4, nursery_extra=4, school_len=4, turnover=6,
             new_noun_at=14, noun_cycle=4, naming_len=2, cost_ramp=4, think_refresh=2, recall_half_life=5, anchor_half_life=60)
RUN_DEMO = globals().get('RUN_DEMO', True)

if RUN_DEMO:
    cfg = Cfg() if FULL else replace(Cfg(), **SMALL)
    com = Community(cfg)
    snapshots = {}                                                          # batteries, for the persistence test
    t0 = time.time()
    for _ in range(cfg.updates):
        com.step()
        if com.u % 5 == 0:
            l = com.log[-1]
            print(f"u {com.u:4d}  right {l['right']:.2f}  length {l['length']:.1f}  thought {l['thought']:.0%}  ages {[com.u - b for b in com.birth]}  {time.time() - t0:.0f}s")
        if com.u in (cfg.updates // 2, cfg.updates): snapshots[com.u] = battery(com)
    bat = snapshots[cfg.updates]


# %% [markdown]
# ## 11. How we tested for language and structure
#
# These are the tests behind every number in the reports. Each one answers a question; each is computed from the
# battery (sec. 9). Most need only *what the agents say*, so they also run directly on the language logs of the real
# runs (sec. 11.6). In the repository: `measure.py` (computed in every run), plus the checks written during the
# analyses (the clash count, the structure test, the controlled value-word test).
#
# **On regression models.** We did not fit regression models. The structure tests are (a) a rank correlation between
# how different two objects are and how different their messages are (topographic similarity), and (b) a predictive
# test: a symbol-to-meaning map *fitted* on trained objects and *tested* on objects never met. Both are below, with a
# warning about (b) learned the hard way (sec. 11.4).
#
# ### 11.1 Do they communicate? (understanding, the blocked control, where wrong picks go)
#
# * **understood**: other agents pick the target from the message (greedy), per pool. **blocked**: the same listeners
#   given silence. The difference is what the message carries. Chance is 1/8.
# * **where wrong picks go**: every foil tests one detail, so a wrong pick says which detail was not heard: a
#   lookalike means the shape was missed, a part foil the part, a value foil the value. `heard_x = right / (right +
#   picks of x's foil)`.

# %%
def understanding(bat):
    T, pools = bat['tidx'], bat['pool']; out = {}
    for p in dict.fromkeys(pools):
        m = torch.tensor([x == p for x in pools])
        r = torch.stack([(pk[m] == T[m]).float().mean() for pk in bat['picks'].values()]).mean()
        b = torch.stack([(pk[m] == T[m]).float().mean() for pk in bat['blocked'].values()]).mean()
        out[p] = dict(understood=round(float(r), 3), blocked=round(float(b), 3))
    return out


def where_wrong_picks_go(bat):
    roles, varied = bat['roles'], torch.tensor([p != 'typical' for p in bat['pool']])
    cnt = collections.Counter()
    for pk in bat['picks'].values():
        role = roles[torch.arange(len(pk)), pk]
        for k, name_ in enumerate(ROLES): cnt[name_] += int(((role == k) & varied).sum())
    tot = max(sum(cnt.values()), 1); right = cnt['target']
    heard = {k: (round(right / (right + cnt[f]), 3) if right + cnt[f] else None) for k, f in
             (('shape', 'lookalike'), ('part', 'part_foil'), ('value', 'value_foil'))}
    return dict(picks={k: round(v / tot, 3) for k, v in cnt.items()}, heard=heard)

# %% [markdown]
# ### 11.2 Is it one shared language? (agreement, the community's lexicon, clashes)
#
# The *core* lexicon of an agent is its phrase for every typical and trained object.
#
# * **agreement**: two agents say the identical phrase for the same object, over all pairs (also the worst pair).
# * **match to the community**: each agent against the *modal* lexicon (the commonest phrase per object among the
#   adults). Newborns' match by age is how fast the language is passed on.
# * **retained**: the modal lexicon now against an earlier one (the founders'): how much survives turnover.
# * **clashes** (E7's test of tangled private codes): per agent, each first symbol's shape (majority). A *clash* is a
#   first symbol that means different shapes for different agents; *names per shape* counts first symbols per shape.
#   Blind spot: when names are two symbols long and share first symbols (E8), it counts clashes nobody has, so also
#   count **full phrases per shape**.

# %%
def _core(bat, i): return [m for m, p in zip(bat['phrases'][i], bat['pool']) if p in ('typical', 'train')]
def _elders(bat, adult_age=None):
    adult_age = adult_age or Cfg().adult_age
    e = [i for i, a in enumerate(bat['ages']) if a >= adult_age]
    return e if len(e) > 1 else list(range(len(bat['ages'])))


def agreement(bat, who=None):
    who = who or list(range(len(bat['phrases'])))
    pairs = [sum(a == b for a, b in zip(_core(bat, i), _core(bat, j))) / len(_core(bat, i)) for i, j in itertools.combinations(who, 2)]
    return dict(mean=round(sum(pairs) / len(pairs), 3), worst_pair=round(min(pairs), 3))


def modal_lexicon(bat, who=None):
    who = who or _elders(bat); C = [_core(bat, i) for i in who]
    return [collections.Counter(col).most_common(1)[0][0] for col in zip(*C)]


def match_modal(bat):
    M = modal_lexicon(bat)
    return {f"agent {i} (age {bat['ages'][i]})": round(sum(a == b for a, b in zip(_core(bat, i), M)) / len(M), 3) for i in range(len(bat['ages']))}


def retained(earlier, later):
    """Share of the community's lexicon unchanged (same battery objects)."""
    a, b = modal_lexicon(earlier), modal_lexicon(later)
    return round(sum(x == y for x, y in zip(a, b)) / len(a), 3)


def clashes(bat, min_n=3):
    own = [collections.defaultdict(collections.Counter) for _ in bat['phrases']]
    for i, ph in enumerate(bat['phrases']):
        for o, m, p in zip(bat['T'].tolist(), ph, bat['pool']):
            if p in ('typical', 'train', 'held') and m: own[i][m[0]][o[0]] += 1
    maps = [{x: c.most_common(1)[0][0] for x, c in o.items() if sum(c.values()) >= min_n} for o in own]
    users = collections.defaultdict(list); names = collections.defaultdict(set)
    for m in maps:
        for x, sh in m.items(): users[x].append(sh); names[sh].add(x)
    shared = [x for x, u in users.items() if len(u) > 1]
    return dict(shared=len(shared), clash=sum(len(set(users[x])) > 1 for x in shared),
                names_per_shape=round(sum(len(v) for v in names.values()) / max(len(names), 1), 2))


def phrases_per_shape(bat):
    """The community phrase per typical shape, how many agents say it, and how many different phrases there are."""
    out = {}
    for k, (o, p) in enumerate(zip(bat['T'].tolist(), bat['pool'])):
        if p != 'typical': continue
        ps = [ph[k] for ph in bat['phrases']]; top, n = collections.Counter(ps).most_common(1)[0]
        out[SHAPE_NAMES[o[0]]] = dict(phrase='-'.join(map(str, top)), agents=f'{n}/{len(ps)}', different=len(set(ps)))
    return out

# %% [markdown]
# ### 11.3 Are there words? (the battery's word finder, and the controlled value-word test)
#
# * **word finder** (`measure.py`, `find_words`): for each meaning (a shape; a part taking a value), the symbol or
#   adjacent pair present in the most messages that have the meaning and the fewest that do not. It is a *word* if
#   present >= 0.8 where the meaning is, and <= 0.2 elsewhere. No assumption about position or about which symbols.
#   `consistency` is the mean presence of each value's best gram (the W1 property).
# * **controlled value words** (13 Dec): for each value `v` of a part, the symbol that best separates *this part
#   departs TO v* from *this part departs to another value*, counted only on shapes whose usual value is not `v` (so a
#   shape's name cannot explain it). A word if the separation is >= 0.8. This is the test that found value words in
#   every run without teachers (6-10 of 15).

# %%
def grams(m): return set((t,) for t in m) | set(zip(m, m[1:]))


def find_words(msgs, member):
    """msgs: list of phrases; member: [n_meanings][n_msgs] bool -> per meaning (gram, present, elsewhere)."""
    vocab = sorted(set().union(*[grams(m) for m in msgs])) if msgs else []
    if not vocab: return [(None, 0.0, 0.0)] * len(member)
    G = torch.zeros(len(msgs), len(vocab), dtype=torch.bool); col = {g_: k for k, g_ in enumerate(vocab)}
    for r_, m in enumerate(msgs):
        for g_ in grams(m): G[r_, col[g_]] = True
    out = []
    for row in member:
        row = torch.tensor(row)
        if row.sum() == 0: out.append((None, 0.0, 0.0)); continue
        p_in = G[row].float().mean(0); p_out = G[~row].float().mean(0) if (~row).any() else torch.zeros(len(vocab))
        j = int((p_in - p_out - 1e-6 * torch.tensor([len(g_) for g_ in vocab])).argmax())
        out.append((vocab[j], float(p_in[j]), float(p_out[j])))
    return out


def departs(o, P): return [(q, o[1 + q]) for q in range(NPART) if o[1 + q] != P[o[0]][q]]


def words(bat, proto, i, n_shapes=None):
    """Agent i's words (the battery's W1 test): value words, nouns, consistency."""
    P = proto.tolist(); idx = [k for k, p in enumerate(bat['pool']) if p in ('typical', 'train')]
    objs = [bat['T'][k].tolist() for k in idx]; msgs = [bat['phrases'][i][k] for k in idx]
    vals = [(q, v) for q in range(NPART) for v in range(NV)]
    vw = find_words(msgs, [[(q, v) in departs(o, P) for o in objs] for q, v in vals])
    shapes = sorted({o[0] for o in objs})
    nw = find_words(msgs, [[o[0] == s_ for o in objs] for s_ in shapes])
    real = lambda w_: w_[0] is not None and w_[1] >= 0.8 and w_[2] <= 0.2
    return dict(value_words={VALUE_NAMES[q][v]: w_[0] for (q, v), w_ in zip(vals, vw) if real(w_)},
                nouns={SHAPE_NAMES[s_]: w_[0] for s_, w_ in zip(shapes, nw) if real(w_)},
                consistency=round(sum(w_[1] for w_ in vw) / len(vw), 3),
                _word_of={qv: (w_[0] if real(w_) else None) for qv, w_ in zip(vals, vw)},
                _noun_of={s_: (w_[0] if real(w_) else None) for s_, w_ in zip(shapes, nw)})


def value_words_controlled(bat, proto, min_age=0, thr=0.8):
    P = proto.tolist(); out = {}
    for q in range(NPART):
        for v in range(NV):
            cnt = {'to': collections.Counter(), 'other': collections.Counter()}; n = {'to': 0, 'other': 0}
            for i, ph in enumerate(bat['phrases']):
                if bat['ages'][i] < min_age: continue
                for o, m in zip(bat['T'].tolist(), ph):
                    s_ = o[0]
                    if P[s_][q] == v or o[1 + q] == P[s_][q]: continue
                    k = 'to' if o[1 + q] == v else 'other'; n[k] += 1
                    for x in set(m): cnt[k][x] += 1
            if not n['to'] or not cnt['to']: continue
            sep = lambda x: cnt['to'][x] / n['to'] - cnt['other'][x] / max(n['other'], 1)
            best = max(cnt['to'], key=sep)
            if sep(best) >= thr: out[VALUE_NAMES[q][v]] = (best, round(sep(best), 2))
    return out

# %% [markdown]
# ### 11.4 Is there structure? (composition, topographic similarity, the fit-and-test structure model)
#
# * **own-word composition** (the G1 property): on objects never met, does the agent's message hold *its own* word
#   for the shape and for the departing value (as found by the word finder on trained objects)? Strict: both must be
#   real words.
# * **topographic similarity**: over all pairs of typical and trained objects, the rank correlation (Spearman) between
#   how many attributes differ (shape, and each departing part) and how many message positions differ. 1 = perfectly
#   structure-preserving, 0 = none.
# * **the structure model, fitted and tested**: for each symbol position k, fit a map *symbol at k -> attribute*
#   (majority) on trained objects, then predict the attribute of never-met objects; report the best position. Done for
#   the shape and for the departing value.
#
#   **Warning.** This model is what reported "value at chance" for E7 and E8. It asks one position to predict all 15
#   values on 15 never-met objects, so words that cover only some values, or that move within the phrase, score as
#   chance. The controlled value-word test (11.3) found the words it missed. Keep both: the model checks a strict,
#   positional grammar; the controlled test checks words.
# * **class overlap**: share of symbols used both first in a phrase and later in one (shape words and value words
#   drawn from one pool, as in E8, give a high overlap).

# %%
def own_word_composition(bat, proto, i, pool='held'):
    P = proto.tolist(); W_ = words(bat, proto, i); hits = []
    for o, m, p in zip(bat['T'].tolist(), bat['phrases'][i], bat['pool']):
        if p != pool: continue
        g_ = grams(m); noun = W_['_noun_of'].get(o[0])
        hits.append(noun is not None and noun in g_ and all(W_['_word_of'][d_] is not None and W_['_word_of'][d_] in g_ for d_ in departs(o, P)))
    return round(sum(hits) / max(len(hits), 1), 3)


def spearman(a, b):
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-9))


def topographic_similarity(bat, proto, i, L=8):
    P = proto.tolist(); idx = [k for k, p in enumerate(bat['pool']) if p in ('typical', 'train')]
    meaning = torch.tensor([[o[0]] + [o[1 + q] if o[1 + q] != P[o[0]][q] else -1 for q in range(NPART)] for o in (bat['T'][k].tolist() for k in idx)])
    M = torch.tensor([list(m) + [-1] * (L - len(m)) for m in (bat['phrases'][i][k] for k in idx)])
    iu = torch.triu_indices(len(idx), len(idx), 1)
    dm = (meaning[iu[0]] != meaning[iu[1]]).sum(1).float() + 1e-4 * torch.rand(iu.shape[1], generator=torch.Generator().manual_seed(0))
    dx = (M[iu[0]] != M[iu[1]]).sum(1).float() + 1e-4 * torch.rand(iu.shape[1], generator=torch.Generator().manual_seed(1))
    return round(spearman(dm, dx), 3)


def structure_model(bat, proto, i):
    """Fit symbol-at-position -> attribute on trained objects; accuracy on never-met objects (best position)."""
    P = proto.tolist()
    def attrs(o):
        d_ = departs(o, P); return o[0], (d_[0] if len(d_) == 1 else None)
    tr = [(m, attrs(o)) for o, m, p in zip(bat['T'].tolist(), bat['phrases'][i], bat['pool']) if p == 'train']
    te = [(m, attrs(o)) for o, m, p in zip(bat['T'].tolist(), bat['phrases'][i], bat['pool']) if p == 'held']
    res = {}
    for ai, nm in ((0, 'shape'), (1, 'value')):
        best = 0.0
        for k in range(3):
            c_ = collections.defaultdict(collections.Counter)
            for m, at in tr:
                if at[ai] is not None and len(m) > k: c_[m[k]][at[ai]] += 1
            fit = {x: cc.most_common(1)[0][0] for x, cc in c_.items()}
            t = [fit.get(m[k] if len(m) > k else None) == at[ai] for m, at in te if at[ai] is not None]
            if t: best = max(best, sum(t) / len(t))
        res[nm] = round(best, 3)
    return res


def class_overlap(bat, i):
    C = _core(bat, i); first = {m[0] for m in C if m}; rest = {t for m in C for t in m[1:]}
    return round(len(first & rest) / max(len(first | rest), 1), 3)

# %% [markdown]
# ### 11.5 Does it last? (persistence through turnover)
#
# Compare two batteries far apart in time (in the real runs: before and after every founder was replaced): the
# community phrase per typical shape, the controlled value words, and `retained` (11.2).

# %%
def persistence(earlier, later, proto):
    a, b = phrases_per_shape(earlier), phrases_per_shape(later)
    va, vb = value_words_controlled(earlier, proto), value_words_controlled(later, proto)
    return dict(shape_phrases_unchanged=f"{sum(a[k]['phrase'] == b[k]['phrase'] for k in a)}/{len(a)}",
                value_words_kept={k: va[k][0] for k in va if k in vb and vb[k][0] == va[k][0]},
                lexicon_retained=retained(earlier, later))


def report(bat, proto, earlier=None):
    """Every test on one battery (and persistence against an earlier one)."""
    N = len(bat['phrases']); mean = lambda xs: round(sum(xs) / len(xs), 3)
    out = dict(update=bat.get('update'), ages=bat['ages'])
    if 'picks' in bat: out.update(understanding=understanding(bat), wrong_picks=where_wrong_picks_go(bat))
    out.update(agreement_all=agreement(bat), agreement_elders=agreement(bat, _elders(bat)), match_modal=match_modal(bat),
               clashes=clashes(bat), phrases_per_shape=phrases_per_shape(bat),
               value_words_per_agent=mean([len(words(bat, proto, i)['value_words']) for i in range(N)]),
               nouns_per_agent=mean([len(words(bat, proto, i)['nouns']) for i in range(N)]),
               consistency=mean([words(bat, proto, i)['consistency'] for i in range(N)]),
               value_words_controlled=value_words_controlled(bat, proto, min_age=Cfg().nursery_len if any(a >= Cfg().nursery_len for a in bat['ages']) else 0),
               own_word_composition_never_met=mean([own_word_composition(bat, proto, i) for i in range(N)]),
               topographic_similarity=mean([topographic_similarity(bat, proto, i) for i in range(N)]),
               structure_model_never_met={k: mean([structure_model(bat, proto, i)[k] for i in range(N)]) for k in ('shape', 'value')},
               class_overlap=mean([class_overlap(bat, i) for i in range(N)]))
    if earlier is not None: out['persistence'] = persistence(earlier, bat, proto)
    return out


if RUN_DEMO:                    # on the 25-update community: every test runs (the numbers mean nothing yet)
    for k, v in report(bat, com.world.proto, earlier=snapshots[cfg.updates // 2]).items(): print(f'{k}: {v}')

# %% [markdown]
# ### 11.6 The same tests on the real runs
#
# Every check of a run writes what every agent said for every battery object to `language.jsonl`. The phrase tests
# (11.2-11.5) run on it directly. (The listening tests of 11.1 need the agents themselves; the runs computed them as
# they went, in `checks.jsonl`.) Point `RUN_DIR` at a run of the repository: E7 (pick game) or E8 (grid).

# %%
import os
def battery_from_log(path, update=None):
    rows = [json.loads(l) for l in open(path)]
    r = rows[-1] if update is None else min(rows, key=lambda x: abs(x['update'] - update))
    lex = r['lexicon']; T, pool, phrases = [], [], [[] for _ in r['ages']]
    names = dict(typical='typical', train1='train', held1='held')
    for k, L in lex.items():
        p = names.get(k, 'late' if k.startswith('late') else None)
        if p is None: continue
        said = L.get('said_think', L['said'])
        for n_, o in enumerate(L['objs']):
            T.append(o[:4]); pool.append(p)
            for i in range(len(r['ages'])): phrases[i].append(tuple(said[i][n_]))
    return dict(T=torch.tensor(T), pool=pool, phrases=phrases, ages=r['ages'], update=r['update'])


RUN_DIR = '../results/pick/E7/no_critical_s0'          # or '../results/pick/E8/grid12_s0'
if RUN_DEMO and os.path.exists(os.path.join(RUN_DIR, 'language.jsonl')):
    log = os.path.join(RUN_DIR, 'language.jsonl')
    early, final = battery_from_log(log, 1500), battery_from_log(log)
    for k, v in report(final, make_prototypes(14), earlier=early).items(): print(f'{k}: {v}')
