"""Training for the pick game: the community recipe of community_fade_0, in one-step episodes.

    python -m foraging.pick.train --output results/pick/try --seed 0            (the baseline; see run.py for presets)

One update: one agent speaks to all the others; each listener plays its share of the B episodes.
Reward for an episode: +1 for the right pick, minus `wrong_cost` for a wrong one, minus `symbol_cost` per symbol.
The speaker is paid the same reward (or, with `paid`, its pupils' greedy success).

An agent's life, by its age in updates (in a plain community every agent's age is the update number):
  nursery   proto_only updates with typical objects only, then departures ramp in over `ramp` updates, then
            `nursery_extra` more.  Mistakes are free, exploration is raised, foils are at their nursery level.
  school    over `school_len` updates the cost of a wrong pick and the share of maps with foils rise.
  adult     the final rules.
Who speaks: scripted adults in the first nursery, handing over to the agents over `handover` updates as the first
school begins (adults='none': the agents from the start).  Every agent learns to say what its teachers say
(imitation), where a teacher is a scripted adult or, in a life cycle, an agent that is adult.

Life cycle (turnover > 0): once the founders are adults, every `turnover` updates the oldest agent is replaced by
a newborn.  Newborns are taught by the adult agents; scripted adults never return.  `bottleneck` < 1: a newborn in
its nursery hears about that share of the departures only (the founders hear about all of them).  `paid`: a speaker is paid its pupils' greedy success.

Novelty stream (two-part worlds): the release kinds appear one after another from the first school to
`release_until` of the run.  Late noun (world.new_noun): from `new_noun_at` its typical object appears and the
scripted adults name it for `naming_len` updates (speaking on `naming_share` of the other episodes too); its
departures never appear in training (they are a test).

A stream of late nouns (world.late_nouns = k; plan_experiments.md M1d): noun j arrives at `new_noun_at` + j *
`noun_cycle`.  Naming (`naming_len`): only its typical object appears and the adults name it, as above.  Then all its
variants appear: for `noun_model_len` updates the adults describe them on `model_share` of their episodes (modelling),
after that the agents do (use).  From its arrival, `noun_focus` of the kind requests are about the noun of the moment.
The battery's check at the end of a naming is that noun's arrival test (none of its variants has been met).

Thinking speaker (notes/plan_experiments.md M1b; foraging/pick/think.py).  Every agent keeps a phrase memory of
messages it heard and understood (kept in every run, so the thinking speaker can be measured on the baseline too).
`think` != 'none': once the agents speak (from the end of the first nursery), on `think_share` of the speaker's own
episodes it says its thought instead of its sample; those episodes are left out of its reinforcement update
(they were not sampled from it).  `habit` > 0: the speaker also learns to say its thoughts that were understood.
`bonus` > 0 (appreciation): +bonus in the speaker's advantage, after the rescaling, when a listener picks right on a
kind that speaker has described fewer than `bonus_n` times; with `habit` it also weighs that thought (1 + bonus).

Logs: train.jsonl (every `log` updates), checks.jsonl (the property battery, every `check_every` updates),
language.jsonl (every agent's message for every kind, same times), agents.pt, config.json.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import argparse, json, math, time
import torch
from torch import nn
from torch.distributions import Categorical
from .world import World, WorldCfg, REQ_KIND, REQ_CAT, REQ_REL, TYP, NV, NPART, kind_id
from .adults import Adults
from .agents import Agent
from .measure import Battery, summary_line
from .think import PhraseMemory, think as think_fn
from .recall import SlowStore
from .empathy import Partner, Familiarity
from . import grid as G
THINK_MODES = ('none', 'think', 'samples_only', 'random_phrase')


@dataclass
class TrainCfg:
    world: WorldCfg = field(default_factory=WorldCfg)
    seed: int = 0
    updates: int = 2400
    B: int = 4096
    lr: float = 3e-4
    epochs: int = 3
    chunks: int = 2
    ent_listen: float = 0.01
    ent_speak: float = 0.01
    explore: float = 3.0            # multiplier on the listener's exploration bonus in its nursery
    proto_only: int = 100
    ramp: int = 400
    nursery_extra: int = 400          # long enough for the speakers to finish learning the adults' words
    school_len: int = 400
    handover: int = 100
    wrong_cost: float = 0.5
    symbol_cost: float = 0.02
    cost_ramp: int = 400
    agents: int = 5
    adults: str = 'grammar'          # 'grammar', 'holistic' or 'none'
    imitate: float = 1.0
    imitate_life: float = 0.0        # life cycle: weight of imitating adults once adult oneself
    listener_lr: float = 1.0         # listeners' learning rate relative to speakers'
    adult_floor: float = 0.0         # the scripted adults keep speaking in this share of episodes for good (diagnostic)
    norm_adv: bool = True            # advantages are scaled to unit spread per update (False: only centred; diagnostic)
    nursery_foils: bool = False      # foils at their school level already in the nursery
    turnover: int = 0                # life cycle: updates between replacements (0: no life cycle)
    turnover_from: int = -1          # life cycle: the first replacement (-1: when the founders are adults, nursery + school)
    bottleneck: float = 1.0          # share of departures an agent hears about in its nursery
    paid: bool = False               # speakers are paid their pupils' greedy success
    release_until: float = 0.9       # the last release kind appears at this share of the run
    new_noun_at: int = -1
    naming_len: int = 100
    naming_share: float = 0.3        # share of ordinary episodes the adults also speak in while they name the new noun
    think: str = 'none'              # 'none', 'think', 'samples_only' or 'random_phrase' (see think.py)
    think_share: float = 0.25        # share of the speaker's own episodes it thinks before
    think_beta: float = 0.1          # weight of the own speaker's log-probability in a thought (chosen after stage 0)
    think_k: int = 16                # speaker samples among the candidates
    think_top: int = 0               # >0: the own listener checks only the speaker's `think_top` likeliest tree phrases (0 = all)
    think_chunk: int = 0             # >0: think for at most this many episodes at a time (M1g: a speaker that always thinks)
    think_len: int = 5               # longest phrase-memory string
    think_cap: int = 4000            # most phrase-memory strings
    think_refresh: int = 10          # updates between rebuilding an agent's candidate tree
    memory_half_life: int = 500
    habit: float = 0.0               # weight of learning to say one's own understood thoughts
    bonus: float = 0.0               # appreciation: added to the speaker's advantage on a kind it has rarely described
    bonus_n: int = 5
    battery_think: bool = True       # the battery also measures the thinking speaker
    think_open: bool = False         # M1c: any heard first symbol may take what follows some heard first symbol
    noun_use_at: int = -1            # M1c: from this update the late noun's `world.noun_met` variants appear as targets
    noun_cycle: int = 0              # M1d: updates between the arrivals of the late nouns
    recall_half_life: int = 500      # M1f: half-life (updates) of a memory reader's store of understood episodes (recall.py)
    recall_keep: float = 1.0         # M1f: share of its understood episodes a listener remembers (a small, sampled memory)
    noun_model_len: int = 100        # M1d: after a naming, updates in which the adults describe the noun's variants
    model_share: float = 0.5         # ... on this share of the episodes about them (0: the adults never do)
    noun_focus: float = 0.1          # M1d: share of kind requests about the noun of the moment, from its arrival
    anchor: float = 0.0              # M1h: weight of the slow store's anchor in a thought (recall.SlowStore; 0 = none)
    anchor_half_life: int = 500      # M1h: half-life (updates) of the slow store
    anchor_keep: float = 0.015       # M1h: share of its understood episodes a listener puts in its slow store
    think_cost: float = 1e-3         # cost per symbol inside a thought's score (10 Dec: 0.05 restores the bare noun offline)
    empathy: bool = False            # E6B (empathy.py): from adulthood a thought is judged by the agent's model of a partner
    familiar_w: float = 0.0          # E6B: weight of log(1 + times heard for this kind) in ranking and scoring a thought
    familiar_buckets: int = 2048     # E6B: hashed phrase slots per kind
    empathy_each: bool = False       # E6C: one partner model per other agent; a thought is judged by the model of the listener it is for
    partner_from: str = 'adult'      # E6C: when an agent gets its partner models: 'adult' (E6B) or 'school' (when it starts speaking)
    critical_period: bool = False    # E7: at adulthood a listener's network stops learning; its memory store keeps working
    think_audience: str = ''         # 11 Dec: '' the own listener judges a thought; 'mean' / 'min' the other agents' listeners (think.py)
    grid: bool = False               # 10 Dec: the listener fetches the object by walking a 15 x 15 grid (grid.py)
    grid_ramp: int = 400             # grid: updates over which the objects' radius grows from 2 to 6
    grid_T: int = 60                 # grid: ticks per episode
    ent_act: float = 0.01            # grid: the foragers' entropy bonus
    grid_intent: bool = False        # 12 Dec, E8: the listener chooses an object, its forager is shown that choice and is paid
                                     # for fetching it (motor learning, no language needed); the world's reward for the right
                                     # object goes to the listener (on fetches that went as chosen) and the speaker.  Off: the
                                     # forager sees the listener's beliefs and is paid for the right object (G1, G2), which
                                     # deadlocks when nobody has words yet (E8 v1: chance for 1,525 updates)
    resume: str = ''                 # 10 Dec, N1: a run folder; carry on from its agents.pt (to `updates`, counted from 0)
    ent_updates: int = 0             # 13 Dec, E9 A_more: the speaker's entropy bonus fades over this many updates (0: `updates`),
                                     # so a resumed run keeps the fade of the run it carries on
    newborn_slots: list = field(default_factory=list)   # N1: slots replaced by newborns at the first update (a life cycle)
    gpu_mem_gb: float = 6.0          # cap on this run's GPU memory (0: none).  Without it the allocator's cache grows
                                     # with the thoughts' changing shapes and Windows spills it into RAM (8 Dec freeze)
    check_every: int = 100
    eval_n: int = 512
    log: int = 25

    @property
    def nursery_len(self): return self.proto_only + self.ramp + self.nursery_extra

    def validate(self):
        w = self.world
        if self.adults not in ('grammar', 'holistic', 'none'): raise ValueError(self.adults)
        if self.agents < 3: raise ValueError('at least 3 agents')
        if w.n_late and self.new_noun_at < 0: raise ValueError('world.new_noun / late_nouns needs new_noun_at')
        if self.new_noun_at >= 0 and not w.n_late: raise ValueError('new_noun_at needs world.new_noun or late_nouns')
        if w.late_nouns:
            if self.noun_cycle < self.naming_len + self.noun_model_len: raise ValueError('noun_cycle must hold the naming and the modelling')
            if self.naming_len % self.check_every: raise ValueError('naming_len must be a multiple of check_every (the arrival test is the check at the end of the naming)')
            if not 0 <= self.model_share <= 1 or not 0 <= self.noun_focus < 1: raise ValueError('model_share in [0, 1], noun_focus in [0, 1)')
        elif self.noun_cycle: raise ValueError('noun_cycle needs world.late_nouns')
        if self.recall_half_life <= 0: raise ValueError('recall_half_life must be positive')
        if not 0 < self.recall_keep <= 1: raise ValueError('recall_keep must be in (0, 1]')
        if self.turnover_from >= 0 and (not self.turnover or self.turnover_from < self.nursery_len + self.school_len):
            raise ValueError('turnover_from needs a life cycle and must come after the founders are adults')
        if self.turnover:
            if self.agents * self.turnover < self.nursery_len + self.school_len + 2 * self.turnover:
                raise ValueError('life cycle: agents * turnover must exceed nursery + school + 2 * turnover, or no adult is left to teach')
        elif self.bottleneck < 1 or self.paid or self.imitate_life:
            raise ValueError('bottleneck, paid and imitate_life need a life cycle (turnover > 0)')
        if not 0 < self.bottleneck <= 1: raise ValueError('bottleneck in (0, 1]')
        if self.adult_floor and self.adults == 'none': raise ValueError('adult_floor needs adults')
        if self.noun_use_at >= 0 and (not w.noun_met or self.noun_use_at < self.new_noun_at + self.naming_len):
            raise ValueError('noun_use_at needs world.noun_met and must come after the naming')
        if self.think not in THINK_MODES: raise ValueError(f'think must be one of {THINK_MODES}')
        if self.habit and self.think == 'none': raise ValueError('habit needs a thinking speaker')
        if not 0 < self.think_share <= 1: raise ValueError('think_share in (0, 1]')
        if self.think_chunk < 0: raise ValueError('think_chunk >= 0')
        if self.think_top < 0 or (self.think_top > 0 and self.think != 'think'): raise ValueError("think_top >= 0, and > 0 only with think='think'")
        if self.think != 'none' and not w.sees_map: raise ValueError('the thinking speaker needs a speaker that sees the map')
        if self.anchor < 0 or (self.anchor > 0 and self.think != 'think'): raise ValueError("anchor >= 0, and > 0 only with think='think'")
        if self.anchor_half_life <= 0 or not 0 < self.anchor_keep <= 1: raise ValueError('anchor_half_life > 0, anchor_keep in (0, 1]')
        if self.think_cost < 0: raise ValueError('think_cost >= 0')
        if (self.empathy or self.familiar_w) and (self.think != 'think' or self.think_top <= 0 or self.think_audience):
            raise ValueError('empathy / familiar_w need think=think, think_top > 0 and no think_audience')
        if self.empathy and self.world.reader not in ('memory', 'memory_raw'): raise ValueError('empathy needs the memory listener')
        if self.familiar_w < 0: raise ValueError('familiar_w >= 0')
        if self.empathy_each and not self.empathy: raise ValueError('empathy_each needs empathy')
        if self.partner_from not in ('adult', 'school'): raise ValueError('partner_from: adult or school')
        if self.critical_period and (self.world.reader != 'memory' or self.grid):
            raise ValueError('critical_period needs the memory listener (reader memory: no weights shared with the speaker) and no grid')
        if self.think_audience not in ('', 'mean', 'min') or (self.think_audience and (self.think != 'think' or self.think_top <= 0)):
            raise ValueError("think_audience: '', 'mean' or 'min', and only with think='think' and think_top > 0")
        if self.newborn_slots and (not self.resume or any(not 0 <= s < self.agents for s in self.newborn_slots)):
            raise ValueError('newborn_slots needs resume, and slots in range')
        if self.grid_intent and not self.grid: raise ValueError('grid_intent needs grid')
        if self.grid and (self.grid_T < 1 or self.grid_ramp < 0 or w.n_obj > 8): raise ValueError('grid: grid_T >= 1, grid_ramp >= 0, at most 8 objects')
        w.n_vocab(); w.words()


def to_cfg(d):
    d = dict(d); d['world'] = WorldCfg(**d['world']); return TrainCfg(**d)


def clip_loss(lp, lp_old, adv, mask, eps=0.2):
    # the log-ratio is capped at +-20 (10 Dec, the grid: the listener's action is the object the forager picked up, which
    # the listener may have rated ~impossible; exp of a log-ratio above ~88 is inf, and inf * 0 for a masked row is nan).
    # Masked rows are dropped with where, not multiplied by 0.  Within the cap nothing changes.
    ratio = (lp - lp_old).clamp(-20, 20).exp()
    l = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
    return torch.where(mask > 0, l * mask, torch.zeros_like(l)).sum() / mask.sum().clamp_min(1)


def norm(adv, mask, scale=True):
    if not mask.any(): return torch.zeros_like(adv)                      # nothing counts (M1g: a speaker that always thinks)
    n = mask.sum().clamp_min(1); m = (adv * mask).sum() / n
    if not scale: return adv - m
    s = (((adv - m) ** 2 * mask).sum() / n).sqrt()
    return (adv - m) / (s + 1e-8)


class Schedule:
    """What an agent of a given age meets, and what the world is at a given update."""

    def __init__(self, cfg): self.c = cfg

    def stage(self, age): return 0 if age < self.c.nursery_len else (1 if age < self.c.nursery_len + self.c.school_len else 2)

    def school(self, age): return min(1.0, max(0.0, (age - self.c.nursery_len) / max(self.c.school_len, 1)))

    def dev_frac(self, age): return min(1.0, max(0.0, (age - self.c.proto_only) / max(self.c.ramp, 1)))

    def dev(self, age): return self.c.world.dev * self.dev_frac(age)

    def two(self, age):
        f = self.dev_frac(age)                                       # two-part departures: a small share from the start of the ramp
        return 0.0 if age < self.c.proto_only else self.c.world.two_part * (0.2 + 0.8 * f)

    def odd(self, age):
        w = self.c.world
        return w.odd1 if self.c.nursery_foils else w.odd0 + self.school(age) * (w.odd1 - w.odd0)

    def wrong(self, age): return self.c.wrong_cost * self.school(age)

    def explore(self, age): return self.c.explore if age < self.c.nursery_len else 1.0

    def p_adult(self, u):
        if self.c.adults == 'none': return 0.0
        return 1.0 if u < self.c.nursery_len else max(self.c.adult_floor, 1 - (u - self.c.nursery_len) / max(self.c.handover, 1))

    def symbol(self, u): return self.c.symbol_cost * min(1.0, max(0.0, (u - self.c.nursery_len) / max(self.c.cost_ramp, 1)))

    def released(self, u, n_release):
        if self.c.world.two_part <= 0: return 0
        a, b = self.c.nursery_len, self.c.release_until * self.c.updates
        return int(n_release * min(1.0, max(0.0, (u - a) / max(b - a, 1))))

    def late(self, u):
        """M1d: (index of the noun of the moment, its phase 'naming', 'modelling' or 'use'), or None before the first."""
        c = self.c
        if not c.world.late_nouns or u < c.new_noun_at: return None
        j = min(c.world.late_nouns - 1, (u - c.new_noun_at) // c.noun_cycle); t = u - c.new_noun_at - j * c.noun_cycle
        return j, ('naming' if t < c.naming_len else 'modelling' if t < c.naming_len + c.noun_model_len else 'use')

    def arrival_checks(self):
        """M1d: the update of each late noun's arrival test (the check at the end of its naming)."""
        c = self.c
        return [c.new_noun_at + j * c.noun_cycle + c.naming_len for j in range(c.world.late_nouns)]

    def noun(self, u):
        c = self.c
        if c.world.late_nouns:
            t = [u - c.new_noun_at - j * c.noun_cycle for j in range(c.world.late_nouns)]
            return ['locked' if x < 0 else 'typical' if x < c.naming_len else 'free' for x in t]
        if not self.c.world.new_noun: return 'free'
        if self.c.noun_use_at >= 0 and u >= self.c.noun_use_at: return 'met'
        return 'locked' if u < self.c.new_noun_at else 'typical'

    def imitate(self, age, lifecycle):
        if not lifecycle: return self.c.imitate
        st = self.stage(age)
        return self.c.imitate if st == 0 else (self.c.imitate * (1 - self.school(age)) if st == 1 else self.c.imitate_life)


def make_optimizer(agent, cfg):
    emb = {id(p) for p in agent.speaker.parameters()}
    lis = [p for p in agent.listener.parameters() if id(p) not in emb]
    return torch.optim.Adam([dict(params=list(agent.speaker.parameters()), lr=cfg.lr), dict(params=lis, lr=cfg.lr * cfg.listener_lr)])


@torch.no_grad()
def remember_update(agents, listeners, owner, act, ep, tok, fade, keep=1.0):
    """M1f.  Every agent's store fades once; each listener then remembers the episodes it played and understood
    (picked the target): the message and the target's features.  With keep < 1 it remembers each such episode
    with that probability (drawn from the global generator; with keep = 1 nothing is drawn)."""
    for a in agents: a.listener.fade(fade)
    ok = act == ep['tidx']
    if keep < 1: ok = ok & (torch.rand(len(ok), device=ok.device) < keep)
    for m, j in enumerate(listeners):
        sl = ((owner == m) & ok).nonzero()[:, 0]
        agents[j].listener.remember(tok[sl], ep['lis_in'][sl, ep['tidx'][sl]])


def heard_mask(world, share, seed):
    """Kinds an agent hears about in its nursery: every typical kind and a random share of the others."""
    g = torch.Generator().manual_seed(7000 + seed)
    m = (torch.rand(world.K.NK, generator=g) < share) | (world.K.status == TYP)
    return m.to(world.device)


def run(output, cfg, device='cuda', quiet=False):
    cfg.validate()
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(asdict(cfg), indent=1))
    for f in ('train.jsonl', 'checks.jsonl', 'language.jsonl'): (out / f).write_text('')
    torch.manual_seed(cfg.seed)
    if cfg.gpu_mem_gb > 0 and str(device).startswith('cuda') and torch.cuda.is_available():
        dv = torch.device(device); dv = dv.index if dv.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.gpu_mem_gb * 2 ** 30 / torch.cuda.get_device_properties(dv).total_memory), dv)
    def release():                                                     # hand back what a thought cached
        if str(device).startswith('cuda'): torch.cuda.empty_cache()
    world = World(cfg.world, device, torch.Generator(device=device).manual_seed(1000 + cfg.seed))
    adults = None if cfg.adults == 'none' else Adults(world, cfg.adults, cfg.seed)
    # the late nouns are named by the run's own kind of adults (11 Dec, E6): grammar or holistic; with no adults
    # nobody names them (they just appear: is a word coined?)
    namer = Adults(world, cfg.adults, cfg.seed) if cfg.new_noun_at >= 0 and cfg.adults != 'none' else None
    sch = Schedule(cfg); N = cfg.agents; lifecycle = cfg.turnover > 0
    agents = [Agent(world).to(device) for _ in range(N)]
    opts = [make_optimizer(a, cfg) for a in agents]
    foragers = [G.GridForager().to(device) for _ in range(N)] if cfg.grid else None     # the grid: one forager per agent
    optF = [torch.optim.Adam(f.parameters(), lr=cfg.lr) for f in foragers] if cfg.grid else None
    grid = G.Grid(device, torch.Generator(device=device).manual_seed(2000 + cfg.seed)) if cfg.grid else None
    birth = [0] * N; born = N                                        # born: how many agents have ever lived (seeds the bottleneck)
    # the bottleneck is for newborns: the founders hear about every kind, so every condition starts from the same language
    heard = [heard_mask(world, 1.0, 0) for i in range(N)] if cfg.bottleneck < 1 else None
    battery = Battery(cfg.world, cfg.seed, device, cfg.eval_n)
    T0 = cfg.nursery_len + cfg.school_len if cfg.turnover_from < 0 else cfg.turnover_from    # turnover begins
    STOP = cfg.world.n_vocab(); new_shape = cfg.world.n_shapes - 1
    V = STOP; NK = world.K.NK
    mems = [PhraseMemory(V, device, cfg.memory_half_life) for _ in range(N)]
    slow = [SlowStore(cfg.world.n_shapes, V).to(device) for _ in range(N)] if cfg.anchor > 0 else None   # M1h
    anchor_of = lambda i: (slow[i], cfg.anchor) if slow is not None else None
    audience_of = lambda i: dict(audience=[agents[j].listener for j in range(N) if j != i], audience_rule=cfg.think_audience) if cfg.think_audience else {}
    trees, tree_at = [None] * N, [-10 ** 9] * N
    partners = [None] * N                                              # E6B: each agent's model of a partner (from adulthood)
    fams = [Familiarity(NK, V, device, cfg.memory_half_life, cfg.familiar_buckets) for _ in range(N)] if cfg.familiar_w > 0 else None
    adult_age = cfg.nursery_len + cfg.school_len
    model_age = adult_age if cfg.partner_from == 'adult' else cfg.nursery_len      # E6C: from when the agent starts speaking
    frozen = [False] * N                                               # E7: listener networks past their critical period
    weights_sum = lambda a: float(sum(p.detach().double().sum() for p in a.listener.parameters()))   # E7: a fingerprint of the network
    each = cfg.empathy_each                                            # E6C: partners[i] is {other agent: its model} from adulthood
    empathy_of = lambda i, j=None: dict(partner=(partners[i][j] if (each and partners[i] is not None and j is not None) else None) if each else partners[i], familiar=(fams[i], cfg.familiar_w) if fams is not None else None) if (cfg.empathy or fams is not None) else {}
    described = torch.zeros(N, NK, device=device)                      # how often each agent has described each kind
    start_u = 0
    if cfg.resume:                                                     # N1: carry on from a run's last checkpoint
        ck = torch.load(Path(cfg.resume) / 'agents.pt', map_location=device, weights_only=False)
        for a, sd in zip(agents, ck['agents']): a.load_state_dict(sd)
        if slow is not None: [x.load_state_dict(sd) for x, sd in zip(slow, ck['slow'])]
        if foragers is not None: [f.load_state_dict(sd) for f, sd in zip(foragers, ck['foragers'])]
        start_u, birth = ck['update'], list(ck['birth'])
        if cfg.updates <= start_u: raise ValueError(f'resume: updates must exceed the checkpoint ({start_u})')
        # the phrase memories are not saved: refill each from the others' thinking messages at the last check
        # (language.jsonl); its counts are soon swamped by what it hears (heard() uses shares, not counts)
        row = [json.loads(l) for l in open(Path(cfg.resume) / 'language.jsonl')]
        row = max((r for r in row if r['update'] <= start_u), key=lambda r: r['update'])
        for i in range(N):
            for L in row['lexicon'].values():
                said = L.get('said_think', L['said'])
                for j in range(N):
                    if j == i or not said[j]: continue
                    tok = torch.full((len(said[j]), cfg.world.max_len), STOP, dtype=torch.long, device=device)
                    for r_, m_ in enumerate(said[j]): tok[r_, :len(m_)] = torch.tensor(m_, device=device)
                    mems[i].hear(tok, torch.ones(len(tok), dtype=torch.bool, device=device))
    lifecycle = lifecycle or bool(cfg.newborn_slots)
    def tree_of(i, u):
        if u - tree_at[i] >= cfg.think_refresh: trees[i] = mems[i].tree(cfg.think_len, cfg.world.max_len, cfg.think_cap, open_first=cfg.think_open); tree_at[i] = u
        return trees[i]
    def measure_think(i, ep):                                          # the battery's thinking speaker: as in training
        if each and partners[i] is not None:                           # E6C: the episodes go to the other agents in turn, as in
            e = len(ep['tidx']); others = [j for j in range(N) if j != i]   # training, each judged by the model of its listener
            outs = [None] * e; res_t = res_o = None
            for n_, j in enumerate(others):
                ix = torch.arange(n_, e, len(others), device=device)
                if len(ix) == 0: continue
                t_, o_ = think_fn(agents[i], ep, tree_of(i, u), 'think', cfg.think_beta, cfg.think_k, idx=ix, top=cfg.think_top, anchor=anchor_of(i), len_cost=cfg.think_cost, **empathy_of(i, j))
                if res_t is None: res_t = torch.empty(e, t_.shape[1], dtype=t_.dtype, device=device); res_o = torch.empty(e, device=device)
                res_t[ix] = t_; res_o[ix] = o_
            release(); return res_t, res_o
        r = think_fn(agents[i], ep, tree_of(i, u), 'think', cfg.think_beta, cfg.think_k, top=cfg.think_top, anchor=anchor_of(i), len_cost=cfg.think_cost, **audience_of(i), **empathy_of(i)); release(); return r
    slow_sd = lambda: {**(dict(slow=[x.state_dict() for x in slow]) if slow is not None else {}),
                       **(dict(foragers=[f.state_dict() for f in foragers]) if foragers is not None else {}),
                       **(dict(partners=[({j: q.net.state_dict() for j, q in p.items()} if each else p.net.state_dict()) if p is not None else None for p in partners]) if cfg.empathy else {}),
                       **(dict(familiar=[f.count.cpu() for f in fams]) if fams is not None else {})}
    start = time.perf_counter(); acc = {}
    def add(k, v, n=1.0):
        a = acc.setdefault(k, [0.0, 0.0]); a[0] += float(v); a[1] += float(n)

    for u in range(start_u, cfg.updates):
        # ------------------------------------------------------------ the life cycle
        slots = []
        if cfg.turnover > 0 and u >= T0 and (u - T0) % cfg.turnover == 0:
            slots = [((u - T0) // cfg.turnover) % N]
            if u == T0: battery.founders = list(getattr(battery, 'modal_lex', None) or []) or None
        if cfg.newborn_slots and u == start_u: slots = list(cfg.newborn_slots)
        for slot in slots:
            agents[slot] = Agent(world).to(device); opts[slot] = make_optimizer(agents[slot], cfg); birth[slot] = u
            mems[slot].reset(); trees[slot] = None; tree_at[slot] = -10 ** 9; described[slot] = 0
            partners[slot] = None; frozen[slot] = False
            if each:                                                   # E6C: a new person; assume they are like me
                for i in range(N):
                    if i != slot and partners[i] is not None: partners[i][slot] = Partner(agents[i].listener, cfg.lr)
            if fams is not None: fams[slot].reset()
            if slow is not None: slow[slot] = SlowStore(cfg.world.n_shapes, V).to(device)
            if foragers is not None: foragers[slot] = G.GridForager().to(device); optF[slot] = torch.optim.Adam(foragers[slot].parameters(), lr=cfg.lr)
            if heard is not None: heard[slot] = heard_mask(world, cfg.bottleneck, cfg.seed * 1000 + born)
            born += 1
            ev = dict(update=u, event='newborn', slot=slot, **(dict(weights=weights_sum(agents[slot])) if cfg.critical_period else {}))
            with open(out / 'train.jsonl', 'a') as f: f.write(json.dumps(ev) + '\n')
        age = [u - b for b in birth]; stage = [sch.stage(a) for a in age]
        if cfg.critical_period:                                            # E7: an adult listener's network stops learning (its store does not)
            for i in range(N):
                if not frozen[i] and age[i] >= adult_age:
                    frozen[i] = True
                    for p_ in agents[i].listener.parameters(): p_.requires_grad_(False)
                    with open(out / 'train.jsonl', 'a') as f:
                        f.write(json.dumps(dict(update=u, event='freeze', slot=i, weights=weights_sum(agents[i]), store=float(agents[i].listener.a_cnt))) + '\n')
        if cfg.empathy:                                                    # E6B: an adult's model of a partner starts as a copy of itself
            for i in range(N):
                if partners[i] is None and age[i] >= model_age:
                    partners[i] = {j: Partner(agents[i].listener, cfg.lr) for j in range(N) if j != i} if each else Partner(agents[i].listener, cfg.lr)
                    with open(out / 'train.jsonl', 'a') as f: f.write(json.dumps(dict(update=u, event='partner', slot=i)) + '\n')
        # with turnover_from, the life cycle's rules (who speaks, who teaches, who imitates) start with the first
        # replacement: before it the run is a plain community (the founders keep imitating the scripted adults)
        cycling = lifecycle and (cfg.turnover_from < 0 or u >= T0)
        if cycling:
            can = [i for i in range(N) if stage[i] >= 1] or list(range(N))
            spk = can[u % len(can)]
        else: spk = u % N
        listeners = [j for j in range(N) if j != spk]; M = len(listeners)
        B = cfg.B; owner = torch.arange(B, device=device) * M // B          # which listener plays each episode
        per = lambda f: torch.tensor([f(age[j]) for j in listeners], device=device, dtype=torch.float)[owner]
        dev_b, two_b, odd_b, wrong_b, expl_b = per(sch.dev), per(sch.two), per(sch.odd), per(sch.wrong), per(sch.explore)
        pupil_b = torch.tensor([stage[j] < 2 for j in listeners], device=device)[owner]
        released, noun = sch.released(u, world.K.n_release), sch.noun(u)
        world.set_state(released, noun)
        world.plural_open = not cfg.world.held_plural or sch.p_adult(u) <= 0      # E10: the wug nouns' plurals appear once the adults are gone
        late = sch.late(u)                                                  # M1d: the noun of the moment
        if late is not None: new_shape = cfg.world.n_shapes - cfg.world.late_nouns + late[0]
        world.focus = (new_shape, cfg.noun_focus) if (late is not None and cfg.noun_focus > 0) else None
        pool = None
        if heard is not None:                                              # the bottleneck: nursery episodes are about heard kinds
            pool = torch.stack([heard[j] if stage[j] == 0 else torch.ones_like(heard[j]) for j in listeners])[owner]
        ep = world.episode(B, dev_b, two_b, odd_b, pool=pool)
        # ------------------------------------------------------------ who speaks
        recall = [a.listener for a in agents if hasattr(a.listener, 'remember')]       # M1f memory readers
        recall_v = [m.version for m in recall]
        cost = sch.symbol(u)
        with torch.no_grad():
            tok, lp_old, _, _, v_old = agents[spk].speak(ep)
            scripted = torch.rand(B, device=device) < sch.p_adult(u)
            if adults is not None and scripted.any(): tok = torch.where(scripted[:, None], adults.messages(ep), tok)
            else: scripted = torch.zeros(B, dtype=torch.bool, device=device)
            thought = torch.zeros(B, dtype=torch.bool, device=device)
            if cfg.think != 'none' and u >= cfg.nursery_len:
                ix = ((~scripted) & (torch.rand(B, device=device) < cfg.think_share)).nonzero()[:, 0]
                if len(ix):
                    for m, j in (enumerate(listeners) if each else [(None, None)]):   # E6C: each thought judged by the model of its listener
                        ixm = ix if m is None else ix[owner[ix] == m]
                        if len(ixm) == 0: continue
                        for c in (ixm.split(cfg.think_chunk) if cfg.think_chunk > 0 else (ixm,)):
                            tok[c] = think_fn(agents[spk], ep, tree_of(spk, u), cfg.think, cfg.think_beta, cfg.think_k, idx=c, top=cfg.think_top, anchor=anchor_of(spk), len_cost=cfg.think_cost, **audience_of(spk), **empathy_of(spk, j))[0]
                    thought[ix] = True; release()
            if namer is not None and late is not None and late[1] == 'modelling' and cfg.model_share > 0:     # M1d: the adults describe the new noun's variants
                model_it = (ep['T'][:, 0] == new_shape) & (ep['req'] == REQ_KIND) & (torch.rand(B, device=device) < cfg.model_share)
                tok = torch.where(model_it[:, None], namer.messages(ep), tok); scripted = scripted | model_it
            if namer is not None and (cfg.new_noun_at <= u < cfg.new_noun_at + cfg.naming_len if late is None else late[1] == 'naming'):     # the adults name the new noun
                # the adults are back for a while: they name the new noun, and speak on a share of ordinary episodes too.
                # (Naming alone would have every agent imitate nothing but one-symbol messages, which teaches all
                # speakers to stop after the noun: seen in a check run, 7 December.)
                name_it = ((ep['T'][:, 0] == new_shape) & (ep['req'] == REQ_KIND)) | (torch.rand(B, device=device) < cfg.naming_share)
                tok = torch.where(name_it[:, None], namer.messages(ep), tok); scripted = scripted | name_it
            thought = thought & ~scripted
            length = (tok != STOP).long().cumprod(1).sum(1).float()
            teach = scripted | (torch.ones(B, dtype=torch.bool, device=device) if (cycling and stage[spk] == 2) else torch.zeros(B, dtype=torch.bool, device=device))
            act = torch.zeros(B, dtype=torch.long, device=device); lpa_old = torch.zeros(B, device=device)
            vl_old = torch.zeros(B, device=device); greedy = torch.zeros(B, dtype=torch.long, device=device)
            fit = torch.zeros(B, cfg.world.n_obj, device=device); lps = torch.zeros(B, cfg.world.n_obj, device=device)
            for m, j in enumerate(listeners):
                sl = owner == m
                logits, v = agents[j].listener(ep['lis_in'][sl], tok[sl])
                dist = Categorical(logits=logits); a = dist.sample()
                act[sl] = a; lpa_old[sl] = dist.log_prob(a); vl_old[sl] = v; greedy[sl] = logits.argmax(-1)
                fit[sl] = logits.softmax(-1); lps[sl] = logits.log_softmax(-1)
            hit = torch.ones(B, dtype=torch.bool, device=device)                # the listener's action counts (pick game: always)
            gd = None; choice = None
            if grid is not None and cfg.grid_intent:                           # E8: the forager fetches what the listener chose
                choice, lp_choice = act.clone(), lpa_old.clone()
                gd = grid.rollout([foragers[j] for j in listeners], owner, nn.functional.one_hot(choice, fit.shape[1]).float(), choice, wrong_b,
                                  (per(lambda a: G.radius_at(a, cfg.grid_ramp)).long() if cycling else G.radius_at(u, cfg.grid_ramp)), T=cfg.grid_T)
                act = gd['picked']; hit = act == choice                        # act: what was picked up (-1: nothing), seen by all
                lpa_old = lp_choice                                            # the listener learns about its choice, when fetched
            elif grid is not None:                                             # the grid: the object picked up is the action
                gd = grid.rollout([foragers[j] for j in listeners], owner, fit, ep['tidx'], wrong_b, (per(lambda a: G.radius_at(a, cfg.grid_ramp)).long() if cycling else G.radius_at(u, cfg.grid_ramp)), T=cfg.grid_T)
                act = gd['picked']; hit = act >= 0                             # -1: nothing picked up in time
                lpa_old = lps.gather(1, act.clamp_min(0)[:, None]).squeeze(1)
            right = (act == ep['tidx']).float()
            r = right - wrong_b * (1 - right) - cost * length
            r_spk = r.clone()
            if cfg.paid: r_spk = torch.where(pupil_b, (greedy == ep['tidx']).float() - cost * length, r_spk)
            learned = (~scripted & ~thought).float()
            adv_s = norm(r_spk - v_old, learned, cfg.norm_adv)
            tkind0 = kind_id(ep['T']); own_kind = (ep['req'] == REQ_KIND) & ~scripted
            novel = own_kind & (described[spk][tkind0] < cfg.bonus_n)
            described[spk] += torch.bincount(tkind0[own_kind], minlength=NK)[:NK].float()
            if cfg.bonus: adv_s = adv_s + cfg.bonus * (novel.float() * right)      # appreciation, after the rescaling
            for m, j in enumerate(listeners): mems[j].hear(tok[owner == m], (right > 0)[owner == m])
            mems[spk].hear(tok[:0], torch.zeros(0, dtype=torch.bool, device=device))   # its memory fades too
            if fams is not None:                                           # E6B: what each listener heard said for each kind
                tk = kind_id(ep['T'])
                for m, j in enumerate(listeners): fams[j].hear(tok[owner == m], tk[owner == m], (right > 0)[owner == m])
                fams[spk].hear(tok[:0], tk[:0], torch.zeros(0, dtype=torch.bool, device=device))
            habit_w = (thought & (right > 0)).float() * (1 + cfg.bonus * novel.float())
            adv_l = torch.zeros(B, device=device)
            for m in range(M):
                sl = owner == m; adv_l[sl] = norm(r[sl] - vl_old[sl], hit[sl].float(), cfg.norm_adv)
            if gd is not None:                                                 # the foragers' advantages, per forager over its live ticks
                advF = G.gae(gd['r'], gd['v'], gd['alive']); retF = advF + gd['v']
                for m in range(M):
                    sl = owner == m; advF[:, sl] = norm(advF[:, sl], gd['alive'][:, sl], cfg.norm_adv)
        frac = u / (cfg.ent_updates or cfg.updates)
        kt = cfg.ent_speak * max(0.1, 1 - frac)
        w_im = [sch.imitate(age[i], cycling) for i in range(N)]
        tkind = kind_id(ep['T'])
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=device)
            for idx in perm.chunk(cfg.chunks):
                loss = torch.zeros((), device=device)
                # the speaker
                _, lp, ent, _, v = agents[spk].speak(ep, idx, forced=tok[idx])
                lm = learned[idx]
                loss = loss + clip_loss(lp, lp_old[idx], adv_s[idx], lm) - kt * (ent * lm).sum() / lm.sum().clamp_min(1) \
                    + 0.5 * ((v - r_spk[idx]) ** 2).mean()
                if cfg.habit:                                                   # learning to say one's understood thoughts
                    hw = habit_w[idx]
                    if (hw > 0).any():
                        ix = idx[hw > 0]
                        loss = loss - cfg.habit * (agents[spk].speak(ep, ix, forced=tok[ix])[1] * habit_w[ix]).sum() / max(len(ix), 1)
                # the listeners
                for m, j in enumerate(listeners):
                    ix = idx[owner[idx] == m]
                    if len(ix) == 0 or frozen[j]: continue                  # E7: past its critical period the network learns nothing
                    logits, v = agents[j].listener(ep['lis_in'][ix], tok[ix])
                    dist = Categorical(logits=logits)
                    one = hit[ix].float()                               # grid: episodes with nothing picked up teach the listener nothing
                    lact = (choice if choice is not None else act)[ix].clamp_min(0)  # E8: its own choice; else what was picked up
                    loss = loss + clip_loss(dist.log_prob(lact), lpa_old[ix], adv_l[ix], one) \
                        - cfg.ent_listen * (expl_b[ix] * dist.entropy()).mean() + 0.5 * ((v - r[ix]) ** 2).mean()
                    if gd is not None:                                  # its forager
                        lpF, entF, vF = G.replay(foragers[j], gd, ix); al = gd['alive'][:, ix]
                        loss = loss + clip_loss(lpF, gd['lp'][:, ix], advF[:, ix], al) - cfg.ent_act * (entF * al).sum() / al.sum().clamp_min(1) \
                            + 0.5 * (((vF - retF[:, ix]) ** 2) * al).sum() / al.sum().clamp_min(1)
                # learning to say what the teachers say
                for i in range(N):
                    if w_im[i] <= 0: continue
                    tm = teach[idx]
                    if i == spk: tm = tm & scripted[idx]                    # not one's own words
                    if heard is not None and stage[i] == 0: tm = tm & (heard[i][tkind[idx]] | (ep['req'][idx] != REQ_KIND))
                    if not tm.any(): continue
                    ix = idx[tm]
                    loss = loss - w_im[i] * agents[i].speak(ep, ix, forced=tok[ix])[1].mean()
                if not torch.isfinite(loss):                            # never silently: counted in train.jsonl as 'skipped'
                    add('skipped', 1.0); continue
                [o.zero_grad() for o in opts]
                if optF is not None: [o.zero_grad() for o in optF]
                loss.backward()
                [nn.utils.clip_grad_norm_(a.parameters(), 0.5) for a in agents]
                [o.step() for o in opts]
                if optF is not None:
                    [nn.utils.clip_grad_norm_(f.parameters(), 0.5) for f in foragers]; [o.step() for o in optF]
        # ------------------------------------------------------------ M1f: the memory readers remember
        if recall:                                     # after the epochs: the update's episodes were learned with the store they were played with
            if [m.version for m in recall] != recall_v: raise RuntimeError('a memory store changed during an update')
            remember_update(agents, listeners, owner, act, ep, tok, 0.5 ** (1 / cfg.recall_half_life), cfg.recall_keep)
        if cfg.empathy:                                # E6B: the partner models (after the epochs, like the stores)
            fade = 0.5 ** (1 / cfg.recall_half_life)
            for p_ in partners:
                for q in ((p_.values() if each else [p_]) if p_ is not None else []): q.fade(fade)
            model = lambda i, j: (partners[i][j] if each else partners[i]) if partners[i] is not None else None
            ok = (act == ep['tidx']) & (torch.rand(B, device=device) < cfg.recall_keep)
            for m, j in enumerate(listeners):                          # as a listener: what partners said and meant
                q = model(j, spk)                                      # (E6C: into the model of the one who spoke)
                if q is None: continue
                sl = ((owner == m) & ok).nonzero()[:, 0]
                q.remember(tok[sl], ep['lis_in'][sl, ep['tidx'][sl]])
            own = (~scripted) & (act >= 0)
            for m, j in (enumerate(listeners) if each else [(None, None)]):    # as the speaker: what the partner actually picked
                q = model(spk, j)
                if q is None: continue
                mine = own if m is None else own & (owner == m)
                ix = mine.nonzero()[:, 0]                              # first predict and learn (the store has not seen these picks yet)
                if len(ix):
                    ix = ix[torch.randperm(len(ix), device=device)[:512]]
                    with torch.no_grad():
                        cp = (q(ep['lis_in'][ix], tok[ix])[0].argmax(-1) == act[ix]).float().mean()
                        cs = (agents[spk].listener(ep['lis_in'][ix], tok[ix])[0].argmax(-1) == act[ix]).float().mean()
                    add('cal_partner', cp); add('cal_self', cs)
                    if each:                                           # E6C: towards a young listener (not yet adult) and an adult one
                        g_ = 'young' if age[j] < adult_age else 'adult'
                        add('cal_partner_' + g_, cp); add('cal_self_' + g_, cs)
                        if age[spk] < adult_age:                       # and from a speaker still at school
                            add('cal_partner_school', cp); add('cal_self_school', cs)
                    add('partner_loss', q.learn(ep['lis_in'][ix], tok[ix], act[ix]))
                sl = (mine & (torch.rand(B, device=device) < cfg.recall_keep)).nonzero()[:, 0]
                q.remember(tok[sl], ep['lis_in'][sl, act[sl]])
        if thought.any():                              # E6C/E7 readouts: thought length by listener and by scene (every thinking run)
            th = thought & (ep['req'] == REQ_KIND)
            young_b = torch.tensor([age[j] < adult_age for j in listeners], device=device)[owner]
            tgt = ep['T']; typ = th & ((tgt[:, 1:4] == world.proto[tgt[:, 0]]).all(1))
            same = (ep['objs'][:, :, 0] == tgt[:, 0:1]).sum(1) > 1      # another object of the target's shape is in the scene
            groups = dict(young=th & young_b, adult=th & ~young_b, dep=th & ~typ,                         # ('departing' would mix into right_departing)
                          alone=typ & ~same, contrast=typ & same, alone_young=typ & ~same & young_b, alone_adult=typ & ~same & ~young_b)
            for k_, msk in groups.items():
                if msk.any():
                    add('len_' + k_, length[msk].mean()); add('bare_' + k_, (length[msk] == 1).float().mean())
                    add('right_' + k_, right[msk].mean())
        if slow is not None:                           # M1h: the slow stores, the same way (after the epochs, so a thought used the store it was played with)
            remember_update([type('A', (), dict(listener=x))() for x in slow], listeners, owner, act, ep, tok, 0.5 ** (1 / cfg.anchor_half_life), cfg.anchor_keep)
        # ------------------------------------------------------------ logs
        add('right', right.mean()); add('length', length.mean()); add('scripted', scripted.float().mean()); add('ret', r.mean())
        add('thought', thought.float().mean()); add('novel', novel.float().mean())
        if gd is not None:                                     # the grid: walking, and what the listener understood before walking
            add('grid_none', (act < 0).float().mean()); add('grid_ticks', gd['ticks'].mean())
            if choice is not None: add('fetched', hit.float().mean()); add('chosen_right', (choice == ep['tidx']).float().mean())
            add('understood', (greedy == ep['tidx']).float().mean()); add('radius', G.radius_at(u, cfg.grid_ramp))
        if thought.any(): add('right_thought', right[thought].sum(), thought.sum())
        if learned.any(): add('right_sampled', (right * learned).sum(), learned.sum())
        for name, code in (('kind', REQ_KIND), ('category', REQ_CAT), ('relation', REQ_REL)):
            m = ep['req'] == code
            if m.any(): add('right_' + name, right[m].sum(), m.sum())
        dep = (ep['req'] == REQ_KIND) & (ep['T'][:, 1:4] != world.proto[ep['T'][:, 0]]).any(1)
        if dep.any(): add('right_departing', right[dep].sum(), dep.sum())
        if (u + 1) % cfg.log == 0 or u == cfg.updates - 1:
            row = dict(update=u + 1, **{k: round(a / max(n, 1e-9), 4) for k, (a, n) in acc.items()}, symbol_cost=round(cost, 4),
                       released=released, noun=noun, speaker=spk, ages=age, seconds=round(time.perf_counter() - start, 1))
            acc.clear()
            with open(out / 'train.jsonl', 'a') as f: f.write(json.dumps(row) + '\n')
        if (u + 1) % cfg.check_every == 0 or u == cfg.updates - 1:
            row = battery.run(agents, u + 1, released, noun, stage if cycling else None,
                              think=measure_think if (cfg.battery_think and cfg.world.sees_map and u + 1 >= cfg.nursery_len) else None,
                              full=u == cfg.updates - 1)
            if late is not None: row['late'] = dict(noun=late[0], phase=late[1], arrival_test=(u + 1) in sch.arrival_checks())
            row['memory'] = [list(mm.size()) for mm in mems]
            row['ages'], row['stages'], row['seconds'] = [a + 1 for a in age], stage, round(time.perf_counter() - start, 1)
            lexicon = row.pop('lexicon')
            with open(out / 'language.jsonl', 'a') as f: f.write(json.dumps(dict(update=u + 1, ages=row['ages'], lexicon=lexicon)) + '\n')
            with open(out / 'checks.jsonl', 'a') as f: f.write(json.dumps(row) + '\n')
            if not quiet: print(summary_line(row), flush=True)
            torch.save(dict(agents=[a.state_dict() for a in agents], config=asdict(cfg), update=u + 1, birth=birth, **slow_sd()), out / 'agents.pt')
            if late is not None and row['late']['arrival_test']:          # a copy at every arrival test, for checks afterwards
                torch.save(dict(agents=[a.state_dict() for a in agents], config=asdict(cfg), update=u + 1, birth=birth, **slow_sd()), out / f'agents_arrival{late[0]}.pt')
    (out / 'done').write_text(f'{time.perf_counter() - start:.1f}')
    return out


def load(output, device='cpu'):
    """The agents of a finished (or running) run, its config and world."""
    ck = torch.load(Path(output) / 'agents.pt', map_location=device, weights_only=False)
    cfg = to_cfg(ck['config']); world = World(cfg.world, device, torch.Generator(device=device).manual_seed(0))
    agents = []
    for sd in ck['agents']:
        a = Agent(world).to(device); a.load_state_dict(sd); a.eval(); agents.append(a)
    return agents, cfg, world, ck


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--updates', type=int, default=2400); p.add_argument('--shapes', type=int, default=10)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    run(a.output, TrainCfg(world=WorldCfg(n_shapes=a.shapes), seed=a.seed, updates=a.updates), a.device)
