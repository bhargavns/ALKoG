# %% [markdown]
# # ALKoG, part 4: a language seeded and passed down (English nouns and their plurals, E11)
#
# Part 3 (`03_generative_language.ipynb`) is a language the agents invent with no teachers. This notebook is the other
# half. Scripted adults speak a small piece of a real language: twelve English nouns, with their plurals. They speak to
# the founders in their nursery, then hand over and are never heard again. Every founder is later replaced by a
# newborn, who learns only from agents. The question is what happens to English on its way down the generations.
#
# The run is E11 (14 Dec 2026). It follows E10, the same design with Arapaho nouns, which was stopped at 1,100 updates
# to try English. Everything except the world and the adults is E7's design from part 1 (`01_pick_game.ipynb`): the
# same agents, memory stores, thought, rewards and life cycle. Every piece is written out in plain PyTorch. Where the
# full project differs, the cell says so and names the file in the repository (`foraging/pick/...`).
#
# **How to read it.**
# * Section 1 covers the goal and what happened. Section 1b covers how we got here.
# * Sections 2-8 build the world, the scripted adults, the agents, the rewards, the life cycle and one training
#   update. Sections 3, 4, 7 and 8 are where this notebook differs from part 1.
# * Sections 9-11 cover the battery and the tests.
# * Section 12 follows English through the real run, check by check.
#
# The real run trained on a GPU: 3,550 updates in about 5 hours. Section 10 trains only 25 updates, to show that the
# code runs.

# %% [markdown]
# ## 1. What we set out to do, and what happened
#
# | Objective | How it is met (implementation) | Result (one seed) |
# |---|---|---|
# | **Seed a real language** | Twelve English nouns (sec. 3). One object is the bare stem ("dog"). More than one is the noun's own plural, of four kinds: -s (dogs), -es (boxes), a word of its own (men, children, feet, teeth, mice, geese), or unchanged (sheep). | At the end of their nursery the founders understood the adults' messages 0.98 for one object and 0.82 for more than one. |
# | **Number must be said** | The **count foil**: the scene often holds the same object in the other number, so "dog" vs "dogs" decides the pick (sec. 3.3). | One vs more than one understood 1.00 at the end, for every noun. |
# | **Pass it down** | The adults speak only in the founders' nursery and hand over over 100 updates. From then on there is E7's life cycle: 10 agents, turnover 225, every founder replaced by 3,550. Newborns learn from adult agents only. | At the end, every agent past its nursery says the same phrase for every noun in both numbers (agreement 1.00). |
# | **The wug test** | Bird (-s) and goose (geese) are never met as more than one while the adults speak, so "geese" is never heard. | Both get **-s**: "bird -s", "goose -s". This was already the founders' answer at 900, before they had ever met two birds. |
# | **Frequency** | Dog, man, child and foot are 3 times as common. In English the irregulars are among the most common nouns. | Being common did not save the irregulars (below). |
#
# **What English became** (sec. 12):
# * **The plural regularized.** More than one is the root + **-s** on all 12 nouns. -es merged into -s early (by 1,000).
# * **Irregular plurals became roots.** "men", "feet", "mice" and "children" now name the noun in both numbers: "men -s"
#   is several men, and the word for one man is built on "men" too. "Teeth" was lost; "tooth -s" took its place.
# * **The singular got a marker.** The community says "root + foot" for one: "cat foot", "box foot", "men foot". It
#   took the word "foot" for "one", used on 10 of the 12 nouns. Dog and child use "child" instead: "dog child",
#   "children child". The adults never marked the singular. Why this happened has not been tested.
# * **The taught English is no longer understood.** At the end, the agents pick the right object from the adults'
#   original messages only 0.37 of the time for one object and 0.64 for more than one. Their own language is
#   understood 1.00 in both numbers.
# * **Path**: at 1,000 the irregulars were intact, -es had become -s, and "sheep" had become "sheep -s". By 1,300 the
#   double plurals had appeared ("men -s") and "foot" and "child" had become number words. By 3,000 it had settled.
#
# E10 (Arapaho, stopped at 1,100) began the same way: the plural was always marked but regularized to one ending (-no),
# and a singular marker was invented from the noun "hoh'onookee" (rock).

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
# | **Seed a real language** (E10, E11) | 13 Dec: after languages the agents invent (part 3), see what happens to a human language handed to them: which forms survive transmission, which regularize, what newborns do with a word they never heard. | sec. 3-4 |
# | **Only typical objects, one or more than one** | Number is the one thing to mark, so changes to it are easy to read. Objects never depart from their prototype; half come as two or three. | `World`, sec. 3 |
# | **The count foil** | Without it, "dog" would pick a dog whatever the number, and the plural would carry nothing. | `World.scene`, sec. 3.3 |
# | **Wug nouns**, and **frequency** | The classic test of a productive rule (Berko's "wug"). Frequency, because in English the common nouns keep their irregular plurals. | `held_plural`, `shape_weights` |
# | **English after Arapaho** | 14 Dec: Arapaho's endings were opaque to the reader. English has regular, irregular and unchanged plurals in one small set, and the result can be read at a glance. | `english.py` |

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
# ## 2. The settings of the run
#
# These are E11's settings (`foraging/pick/experiments.py`, `E11 english`). The agents, memories, thought and life cycle
# are E7 no_critical's, with 10 agents. The world is the noun world of sec. 3, and scripted adults speak at the start
# (`adults = 'grammar'`).

# %%
NV, NPART, NCOUNT = 5, 3, 3     # values per part (unused here: objects are always typical); counts one, two, three


@dataclass
class Cfg:
    # ---- the world (sec. 3)
    n_shapes: int = 12          # the twelve nouns
    n_obj: int = 8              # objects in a scene
    number: float = 0.5         # share of objects that are more than one (two or three)
    contrast: float = 0.5       # (unused: with no departures there is no same-shape contrast)
    odd0: float = 0.3           # chance of the count foil in the nursery ...
    odd1: float = 0.6           # ... and after school
    vocab: int = 23             # 12 stems + 6 irregular plurals + -s, -es + 3 spare; 23 is STOP
    max_len: int = 8
    # ---- the scripted adults (sec. 4, 7)
    handover: int = 100         # the adults speak in every episode of the founders' nursery, then fade out over 100 updates
    # ---- the community and its life cycle (sec. 7)
    agents: int = 10
    turnover: int = 225         # one agent replaced every 225 updates: a life of 2,250
    bottleneck: float = 0.5     # (every object here is typical, so a newborn hears about all of them)
    proto_only: int = 100       # nursery stages as in E7 (the ramp of variants changes nothing here)
    ramp: int = 400
    nursery_extra: int = 400
    school_len: int = 400       # school: mistakes start to cost, the count foil becomes common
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
    imitate: float = 1.0        # weight of learning to say what the teachers say (scripted adults, then adult agents)
    habit: float = 1.0          # weight of learning to say one's own understood thoughts
    # ---- memory (sec. 5)
    recall_half_life: int = 20
    recall_keep: float = 0.015
    anchor: float = 0.1
    anchor_half_life: int = 500
    anchor_keep: float = 0.015
    memory_half_life: int = 500
    # ---- the thought (sec. 5.5)
    think_k: int = 16
    think_top: int = 16
    think_len: int = 3
    think_cap: int = 4000
    think_refresh: int = 10
    think_cost: float = 0.02
    think_beta: float = 0.0
    seed: int = 0

    @property
    def nursery_len(self): return self.proto_only + self.ramp + self.nursery_extra   # 900

    @property
    def adult_age(self): return self.nursery_len + self.school_len                     # 1,300

# %% [markdown]
# ## 3. The world
#
# ### 3.1 Objects: twelve nouns, one or more than one
#
# An object is `(shape, top, colour, pattern, count)`. The twelve shapes are the twelve nouns. Every shape has a
# prototype (its usual top, colour and pattern), built exactly as in parts 1 and 3. Here objects are always typical:
# no part ever departs. Count is 0 for one object, and 1 or 2 for two or three. Half the objects are more than one.
#
# The listener sees each object as features: one-hot shape, one-hot value of each part (always the shape's usual ones
# here), and one-hot count. Nothing in the features says "noun" or "plural".
#
# **Frequency.** Dog, man, child and foot are drawn 3 times as often as the others (`WEIGHTS`).

# %%
# (stem, kind of plural, plural, frequency weight), in shape order (english.py)
NOUNS = (('dog', 's', 'dogs', 3), ('cat', 's', 'cats', 1), ('bird', 's', 'birds', 1),
         ('box', 'es', 'boxes', 1), ('fox', 'es', 'foxes', 1),
         ('man', 'irregular', 'men', 3), ('child', 'irregular', 'children', 3), ('foot', 'irregular', 'feet', 3),
         ('tooth', 'irregular', 'teeth', 1), ('mouse', 'irregular', 'mice', 1),
         ('sheep', 'unchanged', 'sheep', 1), ('goose', 'irregular', 'geese', 1))
N_NOUNS = len(NOUNS)
WEIGHTS = tuple(n[3] for n in NOUNS)
WUG = (2, 11)                   # bird and goose: never met as more than one while the adults speak (sec. 3.3)
SHAPE_NAMES = tuple(n[0] for n in NOUNS)


def make_prototypes(S, seed=2041, seed2=2043):
    """[S, 3] the usual top, colour and pattern of each shape (the repository's exact construction)."""
    def clashes(Q):
        sh = (Q[:, None] == Q[None]).sum(-1); sh.fill_diagonal_(0)
        return int((sh >= 2).sum()) // 2
    g = torch.Generator().manual_seed(seed)
    P = torch.stack([torch.randperm(NV, generator=g) for _ in range(NPART)], 1)
    g2 = torch.Generator().manual_seed(seed2)
    def grow(draw):
        best = None
        for _ in range(2000):
            Q = torch.cat((P, draw())); c = clashes(Q)
            if c == 0: return Q
            if best is None or c < best[0]: best = (c, Q)
        return best[1]
    while len(P) + NV <= S:
        P = grow(lambda: torch.stack([torch.randperm(NV, generator=g2) for _ in range(NPART)], 1))
    while len(P) < S:
        P = grow(lambda: torch.randint(NV, (1, NPART), generator=g2))
    return P


def kind_id(O): return ((O[..., 0] * NV + O[..., 1]) * NV + O[..., 2]) * NV + O[..., 3]


ROLES = ('target', 'count_foil', 'other')
R_TARGET, R_COUNT, R_OTHER = range(3)

# %% [markdown]
# ### 3.2 Scenes
#
# One episode is a scene of 8 objects in random slots. The speaker knows which one is the target and sees the whole
# scene. The listener must pick the target from the speaker's message.
#
# ### 3.3 The count foil, and the wug nouns
#
# * **The count foil** (slot 6, with probability `odd`: 0.3 in the nursery, rising to 0.6 by the end of school): the
#   same noun in the other number. For one dog, it is two or three dogs; for two or three dogs, it is one dog.
#   With the count foil present, the noun alone is not enough: number must be said.
# * **Never the target twice**: no other object is the same noun in the same number (one, or more than one). The
#   remaining slots hold random objects.
# * **Wug nouns**: while the scripted adults speak (`plural_open` is False), bird and goose only ever appear as one.
#   Nobody hears "birds" or "geese". Once the adults are gone they appear in both numbers, and the agents must say
#   something for more than one.
#
# (`world.py`: `build_kind` with `plural=True`; the departure foils of parts 1 and 3 never fire here, as nothing
# departs.)

# %%
class World:
    def __init__(self, c, device='cpu', seed=0):
        self.c, self.dev = c, device
        self.S = S = c.n_shapes; self.F = S + NPART * NV + NCOUNT              # one-hot shape, parts, count
        self.g = torch.Generator(device=device).manual_seed(1000 + seed)
        self.proto = make_prototypes(S).to(device)
        self.weights = torch.tensor(WEIGHTS, dtype=torch.float, device=device)
        self.held_plural = torch.zeros(S, dtype=torch.bool, device=device); self.held_plural[list(WUG)] = True
        self.plural_open = True                                                # set by training (sec. 7)

    def _rand(self, *shape): return torch.rand(*shape, generator=self.g, device=self.dev)
    def _randint(self, hi, shape): return torch.randint(hi, shape, generator=self.g, device=self.dev)

    def typical(self, s, count=None):
        O = torch.cat((s[:, None], self.proto[s], torch.zeros(len(s), 1, dtype=torch.long, device=self.dev)), 1)
        if count is not None: O[:, 4] = count
        return O

    def sample(self, n):
        """[n, 5] typical objects of random nouns (by frequency), half of them more than one."""
        s = torch.multinomial(self.weights[None].expand(n, -1), 1, replacement=True, generator=self.g).squeeze(1)
        O = self.typical(s)
        many = self._rand(n) < self.c.number
        O[:, 4] = torch.where(many, 1 + self._randint(NCOUNT - 1, (n,)), O[:, 4])
        if not self.plural_open: O[:, 4] = torch.where(self.held_plural[s], 0, O[:, 4])   # the wug nouns: one only
        return O

    def features(self, O):
        oh = nn.functional.one_hot
        return torch.cat([oh(O[..., 0], self.S)] + [oh(O[..., 1 + q], NV) for q in range(NPART)] + [oh(O[..., 4], NCOUNT)], -1).float()

    def scene(self, T, odd, all_foils=False):
        c, B, d, n = self.c, len(T), self.dev, self.c.n_obj
        s, cnt = T[:, 0], T[:, 4]
        objs = [T] + [self.sample(B) for _ in range(n - 1)]
        roles = [torch.full((B,), R_TARGET, device=d)] + [torch.full((B,), R_OTHER, device=d) for _ in range(n - 1)]
        on = torch.ones(B, dtype=torch.bool, device=d) if all_foils else self._rand(B) < odd
        Cf = T.clone(); Cf[:, 4] = torch.where(cnt > 0, 0, 1 + self._randint(NCOUNT - 1, (B,)))   # the other number
        if not self.plural_open: on = on & ~((cnt == 0) & self.held_plural[s])
        objs[6] = torch.where(on[:, None], Cf, objs[6]); roles[6] = torch.where(on, R_COUNT, roles[6])
        objs = torch.stack(objs, 1); roles = torch.stack(roles, 1)
        same = (objs[:, 1:, :4] == T[:, None, :4]).all(-1) & ((objs[:, 1:, 4] > 0) == (T[:, None, 4] > 0))
        if same.any():                                                         # never the target again, in the same number
            ok = torch.ones(B, self.S, dtype=torch.bool, device=d); ok[torch.arange(B, device=d), s] = False
            other = (self._rand(B, self.S) + 2 * ok.float()).argmax(1)
            alt = self.typical(other)[:, None].expand(-1, n - 1, -1)
            objs[:, 1:] = torch.where(same[..., None], alt, objs[:, 1:]); roles[:, 1:] = torch.where(same, R_OTHER, roles[:, 1:])
        return objs, roles

    def episode(self, B, odd, targets=None, all_foils=False):
        d, n = self.dev, self.c.n_obj; r = torch.arange(B, device=d)
        T = self.sample(B) if targets is None else targets
        objs, roles = self.scene(T, odd, all_foils)
        perm = self._rand(B, n).argsort(1)                                     # shuffle: position says nothing
        objs, roles = objs[r[:, None], perm], roles[r[:, None], perm]; tidx = (perm == 0).long().argmax(1)
        feats = self.features(objs)
        return dict(objs=objs, roles=roles, T=T, tidx=tidx, lis_in=feats, spk_in=self.features(T), map_feats=feats,
                    map_mask=torch.arange(n, device=d)[None] != tidx[:, None])


W = World(Cfg())
name = lambda o: SHAPE_NAMES[o[0]] + ('' if o[4] == 0 else f' x{o[4] + 1}')
T = W.typical(torch.tensor([0, 5, 10]), torch.tensor([0, 1, 2]))
ep = W.episode(3, torch.ones(3), targets=T, all_foils=True)
for b in range(3):
    print('target:', name(ep['T'][b].tolist()), '| scene:', [f'{name(o)} ({ROLES[k]})' for o, k in zip(ep['objs'][b].tolist(), ep['roles'][b].tolist())])

# %% [markdown]
# ## 4. Messages, and the English the adults speak
#
# A message is up to 8 symbols out of 23, then STOP (symbol 23). The agents see only symbol ids. The names below are
# for reading the results:
#
# | symbols | what the adults use them for |
# |---|---|
# | 0-11 | the twelve stems, in shape order: dog, cat, bird, box, fox, man, child, foot, tooth, mouse, sheep, goose |
# | 12-17 | the six irregular plurals: men, children, feet, teeth, mice, geese |
# | 18, 19 | the endings -s and -es |
# | 20-22 | spare: the adults never use them |
#
# **What the scripted adults say** (`adults.py`, `noun_message`) is the stem for one object. For more than one, they
# say the noun's own plural, whatever the number (two or three):
#
# | kind | one | more than one | symbols |
# |---|---|---|---|
# | regular -s | dog | dog -s | 0 / 0 18 |
# | regular -es | box | box -es | 3 / 3 19 |
# | irregular | man | men | 5 / 12 |
# | unchanged | sheep | sheep | 10 / 10 |
#
# An irregular plural is **one** symbol and a regular one is **two**. The symbol cost favours keeping "men". The pull
# toward one rule favours "man -s". "Sheep" is the same for one and many, so with the count foil present the adults'
# own "sheep" cannot be understood for more than one.

# %%
IRREGULAR = tuple(n[2] for n in NOUNS if n[1] == 'irregular')               # men, children, feet, teeth, mice, geese
S_END, ES_END = N_NOUNS + len(IRREGULAR), N_NOUNS + len(IRREGULAR) + 1      # 18, 19


def plural_form(s):
    stem, kind, pl, _ = NOUNS[s]
    if kind == 's': return (s, S_END)
    if kind == 'es': return (s, ES_END)
    if kind == 'irregular': return (N_NOUNS + IRREGULAR.index(pl),)
    return (s,)                                                                # unchanged


PLURAL_FORMS = tuple(plural_form(s) for s in range(N_NOUNS))
SYMBOL_NAMES = list(SHAPE_NAMES) + list(IRREGULAR) + ['-s', '-es'] + [f'x{i}' for i in range(20, 23)]
say = lambda m: ' '.join(SYMBOL_NAMES[t] for t in m) if m else '(nothing)'


class Adults:
    """The scripted adults: the stem for one, the noun's plural form for more than one."""
    def __init__(self, c, device):
        self.STOP, self.L = c.vocab, c.max_len
        F = torch.full((N_NOUNS, 2), -1, dtype=torch.long)
        for s, f in enumerate(PLURAL_FORMS): F[s, :len(f)] = torch.tensor(f)
        self.forms = F.to(device)

    def messages(self, T):
        """T [B, 5] targets -> [B, L] messages, STOP-padded."""
        many = T[:, 4] > 0; pf = self.forms[T[:, 0]]
        first = torch.where(many, pf[:, 0], T[:, 0]); second = torch.where(many, pf[:, 1], torch.full_like(first, -1))
        tok = torch.full((len(T), self.L), self.STOP, dtype=torch.long, device=T.device)
        tok[:, 0] = first; tok[:, 1] = torch.where(second >= 0, second, tok[:, 1])
        return tok


A_ = Adults(Cfg(), 'cpu')
for s in range(N_NOUNS):
    one, many = [A_.messages(W.typical(torch.tensor([s]), torch.tensor([c_])))[0] for c_ in (0, 1)]
    strip_ = lambda m: [t for t in m.tolist() if t != Cfg().vocab]
    print(f'{SHAPE_NAMES[s]:6s} one: {say(strip_(one)):8s} {str(strip_(one)):8s}  more than one: {say(strip_(many)):10s} {strip_(many)}')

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
# feature group (shape, top, colour, pattern, count), the share of remembered objects with each value (smoothed toward the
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
        self.V = V; sizes = [S] + [NV] * NPART + [NCOUNT]; self.slices = []; s = 0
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
# ## 7. A life: nursery, school, adulthood, turnover, and the adults who leave
#
# ![A life, and the run](figures/d5_life.png)
#
# Every agent's experience depends on its **age** (updates since it was born), as in part 1:
#
# | stage | ages | what changes |
# |---|---|---|
# | nursery | 0-900 | mistakes free; exploration x3; count foil at 0.3; imitates its teachers |
# | school | 900-1,300 | wrong cost and the count foil ramp up; imitation fades; it starts to speak (and think) |
# | adult | 1,300+ | the full rules; it teaches by speaking |
#
# **The scripted adults** (`train.py`, `Schedule.p_adult`):
# * They speak in *every* episode of the founders' nursery (updates 0-900).
# * Their share then falls from 1 to 0 over the 100 updates of the handover (900-1,000).
# * After that they never return.
#
# While they speak, an episode's message is theirs, whoever the speaker is. Every agent learns to say it (imitation),
# including the speaker of the moment. Their messages are not the speaker's own, so the speaker's PPO and habit losses
# skip them. The wug nouns' plurals stay closed while the adults speak at all.
#
# **Turnover**: from update 1,300 (when the founders become adults), every 225 updates the oldest agent is replaced
# by a newborn. A newborn starts with new networks, empty stores and an empty phrase memory. In 3,550 updates every
# founder is gone. Newborns are taught by the adult agents only.
#
# (The bottleneck of parts 1 and 3, which limits a newborn's nursery to half of the variants, changes nothing here,
# because every object is typical. It is left out.)

# %%
class Schedule:
    def __init__(self, c): self.c = c
    def stage(self, a): return 0 if a < self.c.nursery_len else (1 if a < self.c.adult_age else 2)
    def school(self, a): return min(1.0, max(0.0, (a - self.c.nursery_len) / self.c.school_len))
    def odd(self, a): return self.c.odd0 + self.school(a) * (self.c.odd1 - self.c.odd0)
    def wrong(self, a): return self.c.wrong_cost * self.school(a)
    def explore(self, a): return self.c.explore if a < self.c.nursery_len else 1.0
    def symbol(self, u): return self.c.symbol_cost * min(1.0, max(0.0, (u - self.c.nursery_len) / self.c.cost_ramp))
    def imitate(self, a):
        st = self.stage(a); return self.c.imitate if st == 0 else (self.c.imitate * (1 - self.school(a)) if st == 1 else 0.0)
    def p_adult(self, u):
        """Share of episodes in which the scripted adults speak."""
        return 1.0 if u < self.c.nursery_len else max(0.0, 1 - (u - self.c.nursery_len) / max(self.c.handover, 1))


sch_ = Schedule(Cfg())
print('scripted adults speak in this share of episodes:', {u: round(sch_.p_adult(u), 2) for u in (0, 899, 925, 950, 975, 1000, 2000)})

# %% [markdown]
# ## 8. One training update
#
# Everything above, in order. The differences from part 1 are marked *(adults)*.
#
# 1. Turnover: replace the oldest agent if it is time.
# 2. Choose the speaker. Split the batch among the listeners, and build each listener's episodes for its age.
# 3. The speaker speaks: it samples in its nursery and thinks after. *(adults)* In a share `p_adult(u)` of the
#    episodes, the scripted adults' message replaces it. Those episodes are never thought about.
# 4. Each listener reads the message with its store and samples a pick.
# 5. Rewards; the phrase memories hear what was understood (the adults' words too).
# 6. PPO epochs: the speaker on its own sampled messages, habit, the listeners, imitation. *(adults)* Everyone
#    imitates the adults' messages, including the speaker. Adult agents' messages are imitated by the young, as in
#    part 1.
# 7. After the epochs: the stores fade and remember.

# %%
class Community:
    def __init__(self, c, device=DEVICE):
        torch.manual_seed(c.seed)
        self.c, self.d = c, device
        self.world = World(c, device, c.seed); self.sch = Schedule(c); self.adults = Adults(c, device); N = c.agents
        self.agents = [Agent(self.world, c).to(device) for _ in range(N)]
        self.opts = [torch.optim.Adam(a.parameters(), lr=c.lr) for a in self.agents]
        self.slow = [Store(self.world.S, c.vocab).to(device) for _ in range(N)]
        self.mems = [PhraseMemory(c.vocab, device, c.memory_half_life) for _ in range(N)]
        self.trees, self.tree_at = [None] * N, [-10 ** 9] * N
        self.birth = [0] * N; self.born = N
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
        self.birth[slot] = self.u; self.born += 1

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
        odd_b, wrong_b, expl_b = per(sch.odd), per(sch.wrong), per(sch.explore)
        p_adult = sch.p_adult(u)
        self.world.plural_open = p_adult <= 0                                  # (adults) the wug nouns' plurals appear once they are gone
        ep = self.world.episode(B, odd_b)
        cost = sch.symbol(u)
        with torch.no_grad():
            # 3 the speaker, and the scripted adults
            tok, lp_old, _, _, v_old = self.agents[spk].speak(ep)
            scripted = torch.rand(B, device=d) < p_adult
            tok = torch.where(scripted[:, None], self.adults.messages(ep['T']), tok)
            thought = torch.zeros(B, dtype=torch.bool, device=d)
            if age[spk] >= c.nursery_len:
                ix = (~scripted).nonzero()[:, 0]
                if len(ix): tok[ix] = think(self.agents[spk], self.slow[spk], ep, ix, self.tree(spk), c); thought[ix] = True
            length = (tok != c.vocab).long().cumprod(1).sum(1).float()
            teach = scripted | torch.full((B,), stage[spk] == 2, dtype=torch.bool, device=d)   # the adults' words, and an adult agent's
            # 4 the listeners choose
            choice = torch.zeros(B, dtype=torch.long, device=d); lp_ch = torch.zeros(B, device=d); vl_old = torch.zeros(B, device=d)
            for m, j in enumerate(listeners):
                sl = owner == m
                logits, v = self.agents[j].listener(ep['lis_in'][sl], tok[sl])
                dist = Categorical(logits=logits); a = dist.sample()
                choice[sl] = a; lp_ch[sl] = dist.log_prob(a); vl_old[sl] = v
            # 5 rewards
            right = (choice == ep['tidx']).float()
            r = right - wrong_b * (1 - right) - cost * length
            learned = (~scripted & ~thought).float()                         # the speaker's own sampled messages
            adv_s = norm(r - v_old, learned)
            adv_l = torch.zeros(B, device=d)
            for m in range(M):
                sl = owner == m; adv_l[sl] = norm(r[sl] - vl_old[sl], torch.ones_like(r[sl]))
            for m, j in enumerate(listeners): self.mems[j].hear(tok[owner == m], (right > 0)[owner == m])
            self.mems[spk].hear(tok[:0], torch.zeros(0, dtype=torch.bool, device=d))
            habit_w = (thought & (right > 0)).float()
            w_im = [sch.imitate(a) for a in age]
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
                    loss = loss + clip_loss(dist.log_prob(choice[ix]), lp_ch[ix], adv_l[ix], torch.ones(len(ix), device=d)) \
                        - c.ent_listen * (expl_b[ix] * dist.entropy()).mean() + 0.5 * ((v - r[ix]) ** 2).mean()
                for i in range(N):                                         # imitation: say what the teachers say
                    if w_im[i] <= 0: continue
                    tm = teach[idx] & (scripted[idx] if i == spk else True)  # (adults) the speaker imitates the adults, not itself
                    if not tm.any(): continue
                    ix = idx[tm]; loss = loss - w_im[i] * self.agents[i].speak(ep, ix, forced=tok[ix])[1].mean()
                for o in self.opts: o.zero_grad()
                loss.backward()
                for a in self.agents: nn.utils.clip_grad_norm_(a.parameters(), 0.5)
                for o in self.opts: o.step()
        # 7 the stores fade and remember the understood episodes (a small share)
        with torch.no_grad():
            for stores, hl, keep in (([a.listener.store for a in self.agents], c.recall_half_life, c.recall_keep), (self.slow, c.anchor_half_life, c.anchor_keep)):
                for s_ in stores: s_.fade(0.5 ** (1 / hl))
                ok = (right > 0) & (torch.rand(B, device=d) < keep)
                for m, j in enumerate(listeners):
                    sl = ((owner == m) & ok).nonzero()[:, 0]
                    stores[j].remember(tok[sl], ep['lis_in'][sl, ep['tidx'][sl]])
        self.log.append(dict(update=u + 1, right=float(right.mean()), length=float(length.mean()), thought=float(thought.float().mean()),
                             scripted=float(scripted.float().mean())))
        self.u += 1

# %% [markdown]
# ## 9. The battery: every noun, as one and as more than one
#
# The battery is a fixed set of scenes, all foils on (so the count foil is always there):
# * `typical`: each of the 12 nouns as one;
# * `typical_many`: each noun as two.
#
# Every agent says what it would say: its thought once past its nursery, its speaker's greedy message before. Every
# other agent picks from each message. The battery also records what the scripted adults *would* say (`ref`), so the
# agents' words can be compared with the taught English at any time.

# %%
POOLS = ('typical', 'typical_many')


@torch.no_grad()
def battery(com):
    w, c, d = com.world, com.c, com.d
    s = torch.arange(w.S, device=d)
    T = torch.cat((w.typical(s), w.typical(s, torch.ones_like(s))))
    pool = ['typical'] * w.S + ['typical_many'] * w.S
    B = len(T); w.g.manual_seed(12345)                                     # the same scenes at every check
    ep = w.episode(B, torch.ones(B, device=d), targets=T, all_foils=True)
    N = len(com.agents); ix = torch.arange(B, device=d)
    said = [think(a, com.slow[i], ep, ix, com.tree(i), c) if com.u - com.birth[i] >= c.nursery_len else a.speak(ep, greedy=True)[0]
            for i, a in enumerate(com.agents)]
    picks = {(i, j): com.agents[j].listener(ep['lis_in'], said[i])[0].argmax(-1).cpu() for i in range(N) for j in range(N) if i != j}
    strip_ = lambda m: tuple(x for x in m.tolist() if x != c.vocab)
    return dict(T=T.cpu(), pool=pool, tidx=ep['tidx'].cpu(), picks=picks,
                phrases=[[strip_(m) for m in sd] for sd in said], ref=[strip_(m) for m in com.adults.messages(T)],
                ages=[com.u - b for b in com.birth], update=com.u)

# %% [markdown]
# ## 10. Starting training
#
# The real run trained on a GPU (RTX 4060 Ti) with B = 4,096: 3,550 updates in about 5 hours (`python -m
# foraging.pick.run E11 --seeds 0 --only english` in the repository). Its results are read from its logs in section 12. Here the
# community is built at full design and trained for 25 updates with a small batch and short stages, so that every
# piece runs: the adults, the handover, the founders' first words and the battery. `FULL = True` gives the real
# settings.

# %%
FULL = False
SMALL = dict(B=256, agents=5, updates=25, proto_only=2, ramp=4, nursery_extra=4, school_len=4, handover=4, turnover=6,
             cost_ramp=4, think_refresh=2, recall_half_life=5, anchor_half_life=60)
RUN_DEMO = globals().get('RUN_DEMO', True)

if RUN_DEMO:
    cfg = Cfg() if FULL else replace(Cfg(), **SMALL)
    com = Community(cfg)
    t0 = time.time()
    for _ in range(cfg.updates):
        com.step()
        if com.u % 5 == 0:
            l = com.log[-1]
            print(f"u {com.u:4d}  right {l['right']:.2f}  length {l['length']:.1f}  adults speak {l['scripted']:.0%}  thought {l['thought']:.0%}  ages {[com.u - b for b in com.birth]}  {time.time() - t0:.0f}s")
    bat = battery(com)


# %% [markdown]
# ## 11. How we tested what happened to English
#
# Each test is computed from the battery (sec. 9). The phrase tests need only *what the agents say*, so they also run
# directly on the language log of the real run (sec. 12). In the repository: `plural.py` (the number readout) and
# `measure.py` (computed in every run).
#
# ### 11.1 Do they communicate number?
#
# * **understood**: other agents pick the target from the message (greedy), for one and for more than one. With the
#   count foil always present, saying only the noun gets about half of these right.
# * **understood the taught English**: the same listeners, given the scripted adults' messages instead of the agents'
#   own. This tells whether the community still understands the language it was given. (On the run's logs it comes from
#   `checks.jsonl`, sec. 12.)

# %%
def understanding(bat):
    T, pools = bat['tidx'], bat['pool']; out = {}
    for p in dict.fromkeys(pools):
        m = torch.tensor([x == p for x in pools])
        out[p] = round(float(torch.stack([(pk[m] == T[m]).float().mean() for pk in bat['picks'].values()]).mean()), 3)
    return out

# %% [markdown]
# ### 11.2 What happened to the plural? (`plural.py`)
#
# Over the agents past their nursery, comparing each agent's phrase for one noun with its phrase for more than one:
#
# * **marked**: share of nouns whose phrase for more than one differs from the phrase for one.
# * **own plural**: share of nouns (wug nouns left out) whose phrase for more than one carries the noun's own taught
#   plural symbols. That is -s for dog, -es for box, the word "men" for man. Sheep counts if nothing is added.
# * **adult form**: share of phrases, for one and for more than one, identical to the adults'.
# * **agree**: share of agent pairs saying the identical phrase, over both numbers.
# * **ending**: for each noun, the symbols the phrase for more than one adds to the phrase for one. For a wug noun,
#   this is what the community invented for a plural it never heard.
# * **drift**: nouns whose community ending is not their own taught plural, frequent and rare separately.
#   Regularization would show up here first on the rare nouns.

# %%
def ending_of(one, many):
    """Symbols beyond the stems (>= 12) in the phrase for more than one that the phrase for one lacks."""
    e = tuple(t for t in many if t >= N_NOUNS and t not in one)
    return e or None


def plural_check(bat, nursery=900):
    k1 = [k for k, p in enumerate(bat['pool']) if p == 'typical']; km = [k for k, p in enumerate(bat['pool']) if p == 'typical_many']
    shapes = [int(bat['T'][k][0]) for k in k1]
    who = [i for i, a in enumerate(bat['ages']) if a >= nursery] or list(range(len(bat['ages'])))
    end_sym = lambda s: tuple(t for t in PLURAL_FORMS[s] if t >= N_NOUNS) or None
    marked, own, adult = [], [], []
    ends, one_ph, many_ph = (collections.defaultdict(collections.Counter) for _ in range(3))
    for i in who:
        for a, b, s in zip(k1, km, shapes):
            one, many = bat['phrases'][i][a], bat['phrases'][i][b]
            marked.append(one != many); adult += [one == bat['ref'][a], many == bat['ref'][b]]
            e = ending_of(one, many); ends[s][e] += 1; one_ph[s][one] += 1; many_ph[s][many] += 1
            if s not in WUG: own.append(e == end_sym(s))
    agree = [bat['phrases'][i][a] == bat['phrases'][j][a] and bat['phrases'][i][b] == bat['phrases'][j][b]
             for i, j in itertools.combinations(who, 2) for a, b in zip(k1, km)]
    mean = lambda xs: round(sum(xs) / max(len(xs), 1), 3)
    modal = {s: c.most_common(1)[0] for s, c in ends.items()}
    drift = {'frequent': [SHAPE_NAMES[s] for s, (e, _) in modal.items() if s not in WUG and e != end_sym(s) and WEIGHTS[s] > 1],
             'rare': [SHAPE_NAMES[s] for s, (e, _) in modal.items() if s not in WUG and e != end_sym(s) and WEIGHTS[s] == 1]}
    return dict(update=bat['update'], n_agents=len(who), marked=mean(marked), own_plural=mean(own), adult_form=mean(adult),
                agree=mean(agree) if agree else None, wug={SHAPE_NAMES[s]: modal.get(s) for s in WUG}, drift=drift,
                one={s: c.most_common(1)[0] for s, c in one_ph.items()}, many={s: c.most_common(1)[0] for s, c in many_ph.items()})


def show_nouns(ch):
    """The community's phrase for one and for more than one, per noun, beside what the adults taught."""
    for s in sorted(ch['one']):
        (p1, n1), (pm, nm) = ch['one'][s], ch['many'][s]
        print(f"  {SHAPE_NAMES[s]:6s} taught {NOUNS[s][0]:6s}/ {NOUNS[s][2]:9s} | one: {say(p1):18s} ({n1}/{ch['n_agents']})"
              f"  more: {say(pm):18s} ({nm}/{ch['n_agents']}){'  (wug)' if s in WUG else ''}{'  (frequent)' if WEIGHTS[s] > 1 else ''}")


if RUN_DEMO:                    # on the 25-update community: every test runs (the numbers mean nothing yet)
    print('understood:', understanding(bat))
    ch = plural_check(bat)
    print({k: v for k, v in ch.items() if k not in ('one', 'many')})
    show_nouns(ch)

# %% [markdown]
# ## 12. English through the generations: the real run
#
# Every check of the run (every 100 updates) writes what every agent said for every battery object, and what the
# adults would say, to `language.jsonl`. The listening tests are in `checks.jsonl`. Only agents past their nursery
# count (age >= 900). The phrases are what the agents actually say, with their thought.
#
# ### 12.1 Understanding, check by check
#
# Adult averages from `checks.jsonl`:
# * **own language**: listeners pick from what the agents say;
# * **taught English**: the same listeners given the scripted adults' messages.
#
# Before 1,300 every agent is still a founder in its nursery or school, and the averages are over all ten. The founders were replaced from 1,300 on, one every 225 updates. The last founder left at 3,325.

# %%
import os
RUN = '../results/pick/E11/english_s0'
HAVE_RUN = os.path.exists(os.path.join(RUN, 'language.jsonl'))


def understood(c, pool, key):
    ad = c['adults'] or list(range(len(c['listening']))); L = c['listening']
    xs = [L[i][pool][key] for i in ad if key in L[i].get(pool, {})]
    return round(sum(xs) / len(xs), 2) if xs else float('nan')


if HAVE_RUN:
    print('update   own language: one  more   |  taught English: one  more   |  adult agents')
    for c in (json.loads(l) for l in open(os.path.join(RUN, 'checks.jsonl'))):
        if c['update'] % 300 and c['update'] not in (100, 1000, 3550): continue
        k = 'thinking' if 'thinking' in c['listening'][0]['typical'] else 'learned'
        print(f"{c['update']:6d}   {understood(c, 'typical', k):18.2f} {understood(c, 'typical_many', k):5.2f}   |"
              f"  {understood(c, 'typical', 'adults'):17.2f} {understood(c, 'typical_many', 'adults'):5.2f}   |  {len(c['adults'])}")

# %% [markdown]
# ### 12.2 The plural, check by check

# %%
def battery_from_log(row, said='said_think'):
    """One row of language.jsonl as a battery (phrases and the adults' reference only)."""
    T, pool, ref, phrases = [], [], [], [[] for _ in row['ages']]
    for p in POOLS:
        L = row['lexicon'][p]; S = L.get(said, L['said'])
        for n_, o in enumerate(L['objs']):
            T.append(o); pool.append(p); ref.append(tuple(L['ref'][n_]))
            for i in range(len(row['ages'])): phrases[i].append(tuple(S[i][n_]))
    return dict(T=torch.tensor(T), pool=pool, ref=ref, phrases=phrases, ages=row['ages'], update=row['update'])


if HAVE_RUN:
    rows = [json.loads(l) for l in open(os.path.join(RUN, 'language.jsonl'))]
    checks = {r['update']: plural_check(battery_from_log(r)) for r in rows}
    show_e = lambda e: '+'.join(SYMBOL_NAMES[t] for t in e[0]) if e and e[0] else 'none'
    for u, ch in checks.items():
        if u % 300 and u not in (100, 1000, 3550): continue
        print(f"u {u:5d}  marked {ch['marked']:.2f}  own plural {ch['own_plural']:.2f}  adult form {ch['adult_form']:.2f}  agree {ch['agree']:.2f}"
              f"  | wug: {', '.join(f'{k} {show_e(v)}' for k, v in ch['wug'].items())}  | drifted: {ch['drift']}")

# %% [markdown]
# ### 12.3 Each noun, at the moments that matter
#
# * **1,000**: the adults have just left. The founders' own English.
# * **1,300**: the founders are adults and the first newborn arrives.
# * **2,200**: about half the founders are gone.
# * **3,550**: every founder is gone. Only agents who never heard the adults are left.

# %%
if HAVE_RUN:
    for u in (1000, 1300, 2200, 3550):
        print(f'\n== update {u}  ({checks[u]["n_agents"]} agents past their nursery)')
        show_nouns(checks[u])

# %% [markdown]
# ### 12.4 Where each new form came from
#
# For each noun, the update at which the community's phrase for one, and for more than one, first took its final
# form and kept it to the end.

# %%
if HAVE_RUN:
    us = sorted(checks)
    def settled(s, key):
        final = checks[us[-1]][key][s][0]
        for k, u in enumerate(us):
            if all(checks[v][key][s][0] == final for v in us[k:]): return u, final
    for s in range(N_NOUNS):
        (u1, p1), (um, pm) = settled(s, 'one'), settled(s, 'many')
        print(f'  {SHAPE_NAMES[s]:6s} one: {say(p1):16s} from {u1:5d}    more than one: {say(pm):16s} from {um:5d}')
