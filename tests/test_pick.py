"""Tests for the pick game (foraging/pick).  CPU, about a minute.

The central check: for every kind of world, the scripted adults' message picks out exactly the target when read
by the rule-based reader (adults.interpret).  If that holds, every map has one right answer and the reward is
well defined.  The battery is checked against scripted agents, for which every measure has a known value.
"""
import json
import pytest
import torch
from foraging.pick.world import (World, WorldCfg, Kinds, kind_id, NV, NPART, TYP, TRAIN, HELD, RELEASE, REQ_KIND, REQ_CAT, REQ_REL,
                                 R_TARGET, R_LAND, R_TWIN, R_LTWIN, R_VALUE, R_COUNT, R_CONF)
from foraging.pick.adults import Adults
from foraging.pick.agents import Agent
from foraging.pick.measure import Battery, find_words, summary_line
from foraging.pick.train import TrainCfg, Schedule, run, load, heard_mask
from foraging.pick.experiments import EXPERIMENTS, BASES, NOT_WITH, make
from foraging.pick.report import report, facts
from foraging.pick import watch

WORLDS = dict(
    base5=WorldCfg(n_shapes=5), base10=WorldCfg(), category=WorldCfg(p_category=0.5),
    minimal=WorldCfg(sees_map=True, odd1=0.6), both=WorldCfg(p_category=0.3, sees_map=True, odd1=0.6),
    two=WorldCfg(two_part=0.5, freq_share=0.15), two_minimal=WorldCfg(two_part=0.5, sees_map=True, p_category=0.3),
    relation=WorldCfg(p_relation=0.5), number=WorldCfg(number=0.3),
    everything=WorldCfg(p_relation=0.3, number=0.3, two_part=0.3, p_category=0.2),
    value_grammar=WorldCfg(grammar='value', two_part=0.5, p_category=0.3, p_relation=0.2, number=0.2),
    new_noun=WorldCfg(n_shapes=11, new_noun=True, two_part=0.3), shapes20=WorldCfg(n_shapes=20, p_category=0.3))


def world(cfg, seed=1): return World(cfg, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('name', list(WORLDS))
def test_every_map_has_one_answer_and_the_adults_name_it(name):
    cfg = WORLDS[name]; w = world(cfg); A = Adults(w); B = 1536; r = torch.arange(B)
    for kw in (dict(dev=0.0, two=0.0, odd=cfg.odd0), dict(dev=cfg.dev, two=cfg.two_part, odd=cfg.odd1),
               dict(dev=cfg.dev, two=cfg.two_part, odd=1.0, all_foils=True)):
        for state in ((0, 'locked'), (w.K.n_release // 2, 'typical'), (w.K.n_release, 'free')):
            w.set_state(*state)
            ep = w.episode(B, **kw); tok = A.messages(ep)
            assert (A.interpret(tok, ep) == ep['tidx']).all()
            assert w._ok(ep['objs']).all()                                         # nothing that may not appear yet
            assert (ep['roles'][r, ep['tidx']] == R_TARGET).all() and ((ep['roles'] == R_TARGET).sum(1) == 1).all()
            copies = (ep['objs'] == ep['objs'][r, ep['tidx']][:, None]).all(-1).sum(1)
            assert (copies[ep['req'] != REQ_REL] == 1).all() and (copies[ep['req'] == REQ_REL] == 2).all()
            assert (tok != A.STOP).sum(1).max() <= cfg.max_len and int(tok.max()) <= A.STOP
            assert ep['valid'].all()


def test_kind_tables():
    for S in (5, 10, 11, 20):
        cfg = WorldCfg(n_shapes=S, new_noun=S == 11, two_part=0.5); K = Kinds(cfg); st, nd = K.status, K.ndep
        main = S - 1 if cfg.new_noun else S
        assert int((st == TYP).sum()) == S and int(((nd == 1)).sum()) == S * 12
        assert int(((st == HELD) & (nd == 1)).sum()) == 15 and not (K.held1 & K.owns).any()
        assert int(K.held1[main:].sum()) == 0
        sh = (K.proto[:, None] == K.proto[None]).sum(-1); sh.fill_diagonal_(0); assert int((sh >= 2).sum()) // 2 <= (0 if S <= 15 else 2)
        if S % 5 == 0: assert (K.owns.sum(0) == S // 5).all()
        # a two-part kind that contains a held one-part departure is held too
        k = torch.arange(K.NK); p = K.parts_of(k); dq = p[:, 1:] != K.proto[p[:, 0]]
        has_held = (K.held1[p[:, 0][:, None], torch.arange(NPART)[None], p[:, 1:]] & dq).any(1)
        assert (st[has_held & (nd <= 2)] == HELD).all()
        assert K.n_release == int((st == RELEASE).sum()) and sorted(K.release_order[st == RELEASE].tolist()) == list(range(K.n_release))
        assert (st[K.frequent] == TRAIN).all() and (nd[K.frequent] == 2).all() and len(K.frequent) == 5
    a, b = Kinds(WorldCfg(n_shapes=5)), Kinds(WorldCfg(n_shapes=10))
    assert (a.proto == b.proto[:5]).all()                                          # the original five keep their looks
    assert a.proto.tolist() == [[4, 3, 0], [2, 1, 1], [0, 2, 2], [3, 0, 4], [1, 4, 3]]   # as in the grid world (prototype.py)


def test_what_may_appear():
    cfg = WorldCfg(n_shapes=11, new_noun=True, two_part=0.5); w = world(cfg); S = cfg.n_shapes
    w.set_state(0, 'locked'); ep = w.episode(2048, cfg.dev, cfg.two_part, 0.9)
    assert not (ep['objs'][..., 0] == S - 1).any()
    assert not (w.status[kind_id(ep['objs'])] == RELEASE).any() and not (w.status[kind_id(ep['objs'])] == HELD).any()
    w.set_state(0, 'typical'); ep = w.episode(4096, cfg.dev, cfg.two_part, 0.9)
    new = ep['objs'][ep['objs'][..., 0] == S - 1]
    assert len(new) > 0 and (new[:, 1:4] == w.proto[S - 1]).all()
    k = w.K.n_release // 3; w.set_state(k, 'free'); ep = w.episode(4096, cfg.dev, cfg.two_part, 0.9)
    rel = kind_id(ep['objs'])[w.status[kind_id(ep['objs'])] == RELEASE]
    assert len(rel) > 0 and (w.release_order[rel] < k).all()
    # before a learner meets departures, nothing on its maps departs
    ep = w.episode(1024, 0.0, 0.0, 0.3)
    assert (ep['objs'][..., 1:4] == w.proto[ep['objs'][..., 0]]).all()


def test_frequent_kinds_and_bottleneck_pool():
    cfg = WorldCfg(two_part=0.5, freq_share=0.15); w = world(cfg); w.set_state(w.K.n_release)
    ep = w.episode(8192, cfg.dev, cfg.two_part, 0.9)
    share = torch.isin(kind_id(ep['T']), w.frequent).float().mean()
    assert 0.12 < share < 0.19
    heard = heard_mask(w, 0.5, 3); pool = heard[None].expand(4096, -1)
    cfg2 = WorldCfg(two_part=0.5); w2 = world(cfg2); w2.set_state(w2.K.n_release)
    ep = w2.episode(4096, cfg2.dev, cfg2.two_part, 0.9, pool=pool)
    assert heard[kind_id(ep['T'])].all() and (w2.status[kind_id(ep['T'])] != TYP).any()
    assert (heard | (w2.status != TYP)).all() and 0.4 < heard[w2.status == TRAIN].float().mean() < 0.6


def test_speaker_inputs():
    cfg = WorldCfg(p_category=0.4, p_relation=0.3, sees_map=True); w = world(cfg); ep = w.episode(1024, 0.3, 0.0, 0.9)
    S, F = cfg.n_shapes, w.F; r = torch.arange(1024)
    cat = ep['req'] == REQ_CAT; rel = ep['req'] == REQ_REL
    x = ep['spk_in'][cat][:, :F]                                                   # a category speaker knows one value only
    assert (x.sum(1) == 1).all() and (x[:, :S] == 0).all()
    assert (x.argmax(1) == S + NV * ep['cq'][cat] + ep['cv'][cat]).all()
    assert (ep['spk_in'][~rel][:, F:2 * F] == 0).all() and (ep['spk_in'][rel][:, F:2 * F].sum(1) > 0).all()
    assert (ep['spk_in'][:, 2 * F:].argmax(1) == ep['req']).all()
    assert (~ep['map_mask'][r, ep['tidx']]).all() and (ep['map_mask'].sum(1) == cfg.n_obj - 1).all()
    w2 = world(WorldCfg()); assert not w2.episode(64, 0.3, 0.0, 0.9)['map_mask'].any()        # a blind speaker
    # relation maps: the target is next to the landmark; its twin is not next to either Y
    roles = ep['roles'][rel]; n = cfg.n_obj
    t = (roles == R_TARGET).long().argmax(1); l = (roles == R_LAND).long().argmax(1)
    assert (((t - l) % n == 1) | ((l - t) % n == 1)).all()
    tw = (roles == R_TWIN).long().argmax(1)
    for off in (1, -1):
        nb = roles[torch.arange(len(roles)), (tw + off) % n]
        assert ((nb != R_LAND) & (nb != R_LTWIN)).all()
    assert w.lis_dim == 3 * F and ep['lis_in'].shape == (1024, n, 3 * F)


def test_minimal_descriptions_are_shorter_and_full_ones_exact():
    cfg = WorldCfg(sees_map=True, odd1=0.6, two_part=0.4); w = world(cfg); w.set_state(w.K.n_release); A = Adults(w)
    ep = w.episode(4096, cfg.dev, cfg.two_part, cfg.odd1, req=torch.zeros(4096, dtype=torch.long))
    short, full = A.kind_message(ep, minimal=True), A.kind_message(ep, minimal=False)
    ls, lf = (short != A.STOP).sum(1), (full != A.STOP).sum(1)
    # shorter forms are rarer in two-part worlds since the shared-value foil (7 Dec)
    assert (ls <= lf).all() and (ls < lf).float().mean() > 0.02 and (A.interpret(full, ep) == ep['tidx']).all()
    assert (full == A.describe(ep['T'])).all()
    # a wrong word is read as another object or as nothing: never as the target by luck of the reader
    wrong = full.clone(); wrong[:, 0] = (wrong[:, 0] + 1) % cfg.n_shapes
    assert (A.interpret(wrong, ep) != ep['tidx']).all()


class ScriptedSpeaker:
    def __init__(self, A): self.A = A


class Scripted:
    """An agent that says what the adults say and reads messages by the adults' rules."""

    def __init__(self, w, A): self.w, self.A, self.training = w, A, False

    def eval(self): return self

    def train(self, mode=True): return self

    def speak(self, ep, idx=None, forced=None, greedy=False):
        tok = self.A.messages(ep); z = torch.zeros(len(tok))
        return tok, z, z, (tok != self.A.STOP).sum(1).float(), z

    def listener(self, lis_in, tok):
        S, F = self.w.S, self.w.F; x = lis_in[..., :F]
        objs = torch.stack([x[..., :S].argmax(-1)] + [x[..., S + NV * q:S + NV * (q + 1)].argmax(-1) for q in range(NPART)] + [x[..., S + NV * NPART:].argmax(-1)], -1)
        pred = self.A.interpret(tok, dict(objs=objs)).clamp_min(0)                 # nothing picked out: slot 0
        return torch.nn.functional.one_hot(pred, lis_in.shape[1]).float(), torch.zeros(len(tok))


@pytest.mark.parametrize('name', ['base10', 'everything', 'new_noun', 'two'])
def test_battery_on_scripted_agents(name):
    cfg = WORLDS[name]; bat = Battery(cfg, 0, 'cpu', n=128)
    agents = [Scripted(bat.w, bat.A) for _ in range(4)]
    released = bat.w.K.n_release // 2
    row = bat.run(agents, 100, released, 'typical' if cfg.new_noun else 'free'); S = row['mean']
    assert S['consistency'] == 1.0 and S['value_words'] == 15 and S['typical_bare'] == 1.0 and S['agreement'] == 1.0
    assert S['nouns'] == (cfg.n_shapes - 1 if cfg.new_noun else cfg.n_shapes)
    for sp in row['speaking']:
        assert sp['distinct'] == 15 and sp['leak'] == 0.0 and all(v == 1.0 for v in sp['own_word'].values()) and all(v == 1.0 for v in sp['exact'].values())
        assert sp['class_overlap'] == 0.0 and sp['topsim'] == row['topsim_adults'] > 0.4
    for L in row['listening']:
        for pool, d in L.items():
            if pool == 'trainlike': assert d['learned'] == 1.0 and d['blocked'] < 0.4; continue
            assert d['learned'] == 1.0 and d['adults'] == 1.0 and d['blocked'] < 0.45, (pool, d)
            assert d['roles_adults'] == {'target': 1.0}
            assert all(v == 1.0 for k, v in d.items() if k.startswith('heard_'))
    assert 'held1_heard_value_adults' in S and 'held1_heard_part_adults' in S and 'held1_heard_noun_adults' in S
    if cfg.p_relation: assert S['relation_heard_order_adults'] == 1.0 and S['relation_heard_relation_adults'] == 1.0
    if cfg.number: assert S['plural_heard_count_adults'] == 1.0
    if cfg.two_part: assert 'fresh2_learned' in S and S['length_frequent'] == S['length_train2'] == 5.0
    if cfg.new_noun: assert S['newnoun1_learned'] == 1.0
    if cfg.p_category: assert S['category_word'] == 1.0 and S['category_held_learned'] == 1.0
    row2 = bat.run(agents, 200, released, 'typical' if cfg.new_noun else 'free')
    assert row2['mean']['stable'] == 1.0 and row2['lexicon'] == row['lexicon']       # the same maps at every check
    assert 'consistency' in summary_line(row2)
    json.dumps(row)                                                              # everything can be logged


def test_battery_sees_a_deaf_listener_and_a_lumping_speaker():
    cfg = WORLDS['base10']; bat = Battery(cfg, 0, 'cpu', n=256)
    class NounOnly(Scripted):                                                    # hears the first word only
        def listener(self, lis_in, tok):
            t = tok.clone(); t[:, 1:] = self.A.STOP
            return super().listener(lis_in, t)
    class Lumper(Scripted):                                                      # says "noun + part word" for every departure
        def speak(self, ep, idx=None, forced=None, greedy=False):
            tok, a, b, c, d = super().speak(ep); tok = tok.clone(); tok[:, 2:] = self.A.STOP
            return tok, a, b, c, d
    S = bat.run([Lumper(bat.w, bat.A) for _ in range(3)], 1)['mean']
    assert S['value_words'] == 0 and S['own_word_held1'] == 0.0 and S['own_word_train1'] == 0.0 and S['typical_bare'] == 1.0
    assert S['exact_train1'] == 0.0 and S['exact_typical'] == 1.0 and S['held1_learned'] < 0.5 and S['held1_adults'] == 1.0
    row = bat.run([NounOnly(bat.w, bat.A) for _ in range(3)], 2); S = row['mean']
    assert S['value_words'] == 15 and S['typical_adults'] == 1.0 and S['held1_adults'] < 0.1 and S['train1_learned'] < 0.1
    assert row['listening'][0]['held1']['roles_adults']['contrast'] > 0.7 and S['held1_heard_marked_adults'] < 0.1    # two typical objects of the shape tie now and then


def test_find_words():
    msgs = [(0, 5, 8), (1, 5, 8), (2, 5, 9), (0, 6, 8), (1,), (2,)]
    import numpy as np
    member = np.array([[True, True, False, False, False, False], [True, False, False, True, True, False]])
    (g1, p1, o1), (g2, p2, o2) = find_words(msgs, member)
    assert g1 == (5, 8) and p1 == 1.0 and o1 == 0.0 and g2 == (0,) and p2 == 2 / 3


def test_schedule_and_validation():
    c = TrainCfg(); s = Schedule(c)
    assert c.nursery_len == 900 and [s.stage(a) for a in (0, 899, 900, 1299, 1300)] == [0, 0, 1, 1, 2]
    assert s.dev(99) == 0 and s.dev(100) == 0 and abs(s.dev(300) - 0.15) < 1e-9 and s.dev(5000) == 0.3
    assert s.wrong(900) == 0 and s.wrong(1100) == 0.25 and s.wrong(1300) == 0.5 and s.odd(0) == 0.3 and abs(s.odd(1300) - 0.9) < 1e-9
    assert s.p_adult(899) == 1 and s.p_adult(950) == 0.5 and s.p_adult(1000) == 0 and s.symbol(900) == 0 and s.symbol(1300) == 0.02
    assert s.explore(0) == 3 and s.explore(900) == 1 and s.released(0, 100) == 0 and s.noun(0) == 'free'
    c2 = TrainCfg(world=WorldCfg(two_part=0.5)); s2 = Schedule(c2)
    assert s2.two(50) == 0 and abs(s2.two(100) - 0.1) < 1e-9 and s2.two(500) == 0.5
    assert s2.released(900, 100) == 0 and s2.released(1530, 100) == 50 and s2.released(2160, 100) == 100
    assert Schedule(TrainCfg(adults='none')).p_adult(0) == 0 and Schedule(TrainCfg(adult_floor=0.1)).p_adult(5000) == 0.1
    life = TrainCfg(agents=6, turnover=400, updates=3000); sl = Schedule(life)
    assert sl.imitate(0, True) == 1 and sl.imitate(1100, True) == 0.5 and sl.imitate(2000, True) == 0 and sl.imitate(2000, False) == 1
    for bad in (dict(bottleneck=0.5), dict(paid=True), dict(agents=5, turnover=300), dict(new_noun_at=5), dict(adults='x'),
                dict(world=WorldCfg(new_noun=True, n_shapes=11))):
        with pytest.raises(ValueError): TrainCfg(**bad).validate()
    with pytest.raises(ValueError): World(WorldCfg(p_relation=0.2, max_len=6))
    with pytest.raises(ValueError): WorldCfg(vocab=10).n_vocab()
    with pytest.raises(ValueError): Adults(world(WorldCfg(p_relation=0.2)), 'holistic')


def test_presets_are_valid():
    for e, conds in EXPERIMENTS.items():
        for c in conds:
            for base in BASES:
                if base in NOT_WITH.get((e, c), ()):
                    with pytest.raises(ValueError): make(e, c, 0, base)
                    continue
                cfg = make(e, c, 0, base)
                if cfg.world.values != NV:                                  # E9 B: 8 values per part needs its own process
                    with pytest.raises(ValueError): World(cfg.world)
                    continue
                World(cfg.world)
                # a full turnover fits; E6B and E6C were run shorter on purpose (speed, 11 Dec: 4 of 5 founders replaced)
                if cfg.turnover and (e, c) not in (('E6B', 'no_adults'), ('E6C', 'no_adults')):
                    assert cfg.updates >= cfg.nursery_len + cfg.school_len + cfg.agents * cfg.turnover
    assert make('E2', 'coin', 1, 'category').world.p_category == 0.3 and make('E1', 'A_baseline', 1, 'category').world.p_category == 0
    assert make('E3', 'paid', 0, 'both').world.sees_map and make('E3', 'paid', 0, overrides=dict(updates=77)).updates == 77
    with pytest.raises(KeyError): make('E9', 'x', 0)


TINY = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=6, eval_n=48, log=3)


def test_runs_end_to_end(tmp_path):
    torch.set_num_threads(2)
    a = run(tmp_path / 'E9' / 'mixed_s0', TrainCfg(world=WorldCfg(two_part=0.5, p_category=0.3, p_relation=0.2, number=0.2, freq_share=0.1, sees_map=True),
                                                   updates=12, **TINY), 'cpu', quiet=True)
    checks = [json.loads(l) for l in (a / 'checks.jsonl').read_text().splitlines()]
    lang = [json.loads(l) for l in (a / 'language.jsonl').read_text().splitlines()]
    assert [c['update'] for c in checks] == [6, 12] and len(lang) == 2 and (a / 'done').exists()
    assert {'typical', 'train1', 'held1', 'train2', 'held2', 'frequent', 'category'} <= set(lang[-1]['lexicon'])
    assert {'relation', 'category', 'category_held', 'plural', 'trainlike'} <= set(checks[-1]['listening'][0])
    agents, cfg, w, ck = load(a); assert len(agents) == 5 and ck['update'] == 12
    b = run(tmp_path / 'E9' / 'life_s0', TrainCfg(world=WorldCfg(two_part=0.4), updates=36, agents=6, turnover=3, bottleneck=0.5, paid=True, imitate_life=0.1, **TINY), 'cpu', quiet=True)
    ev = [json.loads(l) for l in (b / 'train.jsonl').read_text().splitlines()]
    born = [e for e in ev if e.get('event') == 'newborn']
    assert [e['update'] for e in born] == list(range(9, 36, 3)) and [e['slot'] for e in born] == [0, 1, 2, 3, 4, 5, 0, 1, 2]
    last = [json.loads(l) for l in (b / 'checks.jsonl').read_text().splitlines()][-1]
    assert sorted(last['ages']) == sorted(36 - e['update'] for e in born[-6:]) and 'retained' in last['community']
    c = run(tmp_path / 'E9' / 'noun_s0', TrainCfg(world=WorldCfg(n_shapes=11, new_noun=True), updates=12, new_noun_at=8, naming_len=3, **TINY), 'cpu', quiet=True)
    assert 'newnoun1' in [json.loads(l) for l in (c / 'checks.jsonl').read_text().splitlines()][-1]['listening'][0]
    run(tmp_path / 'E9' / 'holistic_s0', TrainCfg(world=WorldCfg(two_part=0.4, p_category=0.3), adults='holistic', adult_floor=0.2, updates=6, **TINY), 'cpu', quiet=True)
    run(tmp_path / 'E9' / 'none_s0', TrainCfg(world=WorldCfg(grammar='value'), adults='none', listener_lr=0.3, nursery_foils=True, norm_adv=False, updates=6, **TINY), 'cpu', quiet=True)
    out = report(tmp_path / 'E9')
    assert set(out) == {'mixed', 'life', 'noun', 'holistic', 'none'} and facts(a)['minutes'] > 0
    watch.show(a); watch.show(a, history=True); watch.show(a, say='train1'); watch.show(a, say='category')


def test_training_step_teaches_the_adults_words(tmp_path):
    """Sixty tiny updates in the nursery: speakers already say the nouns the adults say, and listeners use them."""
    torch.set_num_threads(2)
    out = run(tmp_path / 'n', TrainCfg(world=WorldCfg(n_shapes=5), updates=60, B=512, proto_only=60, check_every=60, eval_n=64, log=20, lr=1e-3), 'cpu', quiet=True)
    row = [json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines()][-1]
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()][-1]
    assert tr['right'] > 0.8 and tr['scripted'] == 1.0
    assert row['mean']['nouns'] >= 4 and row['mean']['typical_bare'] > 0.8


def test_imagined_map():
    cfg = WorldCfg(sees_map=True, odd1=0.6, speaker_map='imagined'); w = world(cfg); A = Adults(w); B = 2048; r = torch.arange(B)
    ep = w.episode(B, cfg.dev, 0.0, cfg.odd1)
    so, st = ep['spk_objs'], ep['spk_tidx']
    assert (so[r, st] == ep['T']).all() and (ep['objs'][r, ep['tidx']] == ep['T']).all()          # the same target on both maps
    assert (ep['map_feats'] == w.features(so)).all() and (~ep['map_mask'][r, st]).all() and (ep['map_mask'].sum(1) == 7).all()
    assert (ep['lis_in'] == w.features(ep['objs'])).all()
    differ = (so != ep['objs']).any(-1).any(-1).float().mean(); assert differ > 0.9                  # mostly another map
    tok = A.messages(ep)
    assert (A.interpret(tok, dict(objs=so)) == st).all()                                            # right for the imagined map
    real = (A.interpret(tok, ep) == ep['tidx']).float().mean(); assert 0.5 < real < 1.0                # not always enough for the real one
    for bad in (WorldCfg(speaker_map='imagined'), WorldCfg(sees_map=True, speaker_map='imagined', p_category=0.2), WorldCfg(speaker_map='x')):
        with pytest.raises(ValueError): World(bad)


def test_two_part_maps_need_both_modifiers():
    """E2 first build: "noun + second modifier", read as the most unusual object with that value, was enough on every
    map.  Now a second two-part object of the shape shares the second value, so both modifiers are needed."""
    cfg = WorldCfg(two_part=1.0, sees_map=True, odd1=0.6); w = world(cfg); w.set_state(w.K.n_release); A = Adults(w); B = 2048
    ep = w.episode(B, 1.0, 1.0, 1.0, req=torch.zeros(B, dtype=torch.long), all_foils=True)      # every target departs
    T = ep['T']; proto = w.proto; objs = ep['objs']; r = torch.arange(B)
    two = (T[:, 1:4] != proto[T[:, 0]]).sum(1) == 2
    assert two.float().mean() > 0.9 and (ep['roles'] == 12).any(1)[two].float().mean() > 0.95
    sh = (ep['roles'] == 12).nonzero()
    for b, j in sh[:300].tolist():
        o, t = objs[b, j], T[b]
        dt = (t[1:4] != proto[t[0]]).nonzero()[:, 0].tolist(); do = (o[1:4] != proto[o[0]]).nonzero()[:, 0].tolist()
        assert o[0] == t[0] and len(do) == 2 and o[1 + dt[-1]] == t[1 + dt[-1]] and not (o == t).all()
    # the shortcut: keep the same-shape objects with the second value, take the most marked; now it ties
    marked = (objs[..., 1:4] != proto[objs[..., 0]]).sum(-1)
    q2 = 2 - (T[:, 1:4] != proto[T[:, 0]]).flip(1).long().argmax(1)
    fits = (objs[..., 0] == T[:, None, 0]) & (objs[r[:, None], :, (1 + q2)[:, None]].squeeze(1) == T[r, 1 + q2][:, None])
    top = torch.where(fits, marked, -1); ties = (top == top.max(1, keepdim=True).values).sum(1)
    placed = (ep['roles'] == 12).any(1)
    assert (ties[placed] >= 2).all()
    assert (A.interpret(A.messages(ep), ep) == ep['tidx']).all()                    # the adults' message is still enough
    assert ((A.messages(ep) != A.STOP).sum(1)[placed] == 5).float().mean() > 0.9   # and it needs both modifiers
    # one-part worlds: maps unchanged (no extra random draws)
    a = World(WorldCfg(), generator=torch.Generator().manual_seed(3)).episode(256, 0.3, 0.0, 0.9)
    assert not (a['roles'] == 12).any()


# ------------------------------------------------------------------ the thinking speaker (M1b)
from foraging.pick.think import PhraseMemory, listener_logp_all, speaker_logp_tree, think


def test_phrase_memory_and_tree():
    V, L = 6, 8; S = V
    mem = PhraseMemory(V, 'cpu', half_life=10, min_first=0.01, min_pair=0.02)
    tok = torch.tensor([[0, 3, 4, S, S, S, S, S], [1, 3, S, S, S, S, S, S], [2, 5, 5, S, S, S, S, S]])
    mem.hear(tok, torch.tensor([True, True, False]))                       # the third was not understood: not heard
    f, p, _ = mem.heard()
    assert f.nonzero()[:, 0].tolist() == [0, 1] and sorted(map(tuple, p.nonzero().tolist())) == [(0, 3), (1, 3), (3, 4)]
    before = mem.first.clone(); mem.hear(tok[:0], torch.zeros(0, dtype=torch.bool)); assert torch.allclose(mem.first, before * 0.5 ** 0.1)
    tr = mem.tree(5, L)
    got = {tuple(t[t != S].tolist()) for t in tr['tok']}
    assert got == {(0,), (1,), (0, 3), (1, 3), (0, 3, 4), (1, 3, 4)}
    for i, (t, par, d) in enumerate(zip(tr['tok'], tr['parent'], tr['depth'])):
        assert int((t != S).sum()) == d
        if d > 1: assert (tr['tok'][par][:d - 1] == t[:d - 1]).all() and tr['depth'][par] == d - 1
        else: assert par == -1
    big = PhraseMemory(V, 'cpu'); big.hear(torch.randint(0, V, (400, L)), torch.ones(400, dtype=torch.bool))
    assert len(big.tree(5, L, cap=50)["tok"]) <= 100 and big.tree(5, L, cap=50)['depth'].max() == 5
    assert PhraseMemory(V, 'cpu').tree(5, L) is None


def test_thought_scores_are_exact():
    torch.manual_seed(0)
    cfg = WorldCfg(two_part=0.5, sees_map=True, odd1=0.6); w = world(cfg); a = Agent(w); a.eval()
    V, L = cfg.n_vocab(), cfg.max_len
    ep = w.episode(6, cfg.dev, 0.5, 0.6)
    mem = PhraseMemory(V, 'cpu'); mem.hear(Adults(w).messages(w.episode(300, cfg.dev, 0.5, 0.6)), torch.ones(300, dtype=torch.bool))
    tr = mem.tree(5, L); M = len(tr['tok']); assert M > 20
    lp = listener_logp_all(a.listener, ep['lis_in'], ep['tidx'], tr['tok'])
    for m in range(0, M, max(1, M // 15)):
        ref = a.listener(ep['lis_in'], tr['tok'][m][None].expand(6, -1))[0].log_softmax(-1).gather(1, ep['tidx'][:, None]).squeeze(1)
        assert torch.allclose(lp[:, m], ref, atol=1e-4)
    ctx = a.speaker.see(ep['spk_in'], ep['map_feats'], ep['map_mask'])
    sp = speaker_logp_tree(a.speaker, ctx, tr)
    for m in range(0, M, max(1, M // 15)):
        assert torch.allclose(sp[:, m], a.speaker(ctx, forced=tr['tok'][m][None].expand(6, -1))[1], atol=1e-4)
    cands = {tuple(t.tolist()) for t in tr['tok']}
    for mode in ('think', 'samples_only', 'random_phrase'):
        tok, own = think(a, ep, tr, mode=mode, k=4)
        assert tok.shape == (6, L) and ((own >= 0) & (own <= 1)).all()
    tok, _ = think(a, ep, tr, mode='think', k=0, beta=0.0, half=False)       # no samples besides the greedy one: the listener's best
    best = lp.max(1).values
    for e in range(6):
        own_lp = a.listener(ep['lis_in'][e:e + 1], tok[e:e + 1])[0].log_softmax(-1)[0, ep['tidx'][e]]
        assert own_lp >= best[e] - 1e-2 or tuple(tok[e].tolist()) not in cands


def test_thinking_runs_end_to_end(tmp_path):
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=6, eval_n=48, log=3, think_k=4, think_refresh=2)
    W = WorldCfg(two_part=0.5, sees_map=True, odd1=0.6)
    for name, kw in (('think_habit_bonus', dict(think='think', habit=1.0, bonus=0.5, think_share=0.5)), ('random_phrase', dict(think='random_phrase', habit=1.0)),
                     ('samples_only', dict(think='samples_only')), ('bonus_only', dict(bonus=0.5))):
        out = run(tmp_path / 'M9' / f'{name}_s0', TrainCfg(world=W, updates=12, **base, **kw), 'cpu', quiet=True)
        tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'right' in l]
        last = [json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines()][-1]
        thought = tr[-1]['thought']
        assert (thought > 0) == (name != 'bonus_only') and tr[0]['thought'] == 0          # no thinking in the first nursery
        if name == 'think_habit_bonus': assert 0.3 < thought < 0.7 and tr[-1]['novel'] > 0
        assert 'thinking' in last['listening'][0]['held2'] and 'own_thinking' in last['listening'][0]['held2']   # measured in every run
        lang = [json.loads(l) for l in (out / 'language.jsonl').read_text().splitlines()][-1]
        assert 'said_think' in lang['lexicon']['held2'] and 'own_word_think_held2' in last['mean'] and len(last['memory']) == 5
        assert 'THINK' in summary_line(last)
    out = report(tmp_path / 'M9'); assert set(out) == {'think_habit_bonus', 'random_phrase', 'samples_only', 'bonus_only'}
    for bad in (dict(think='x'), dict(habit=1.0), dict(think='think', world=WorldCfg())):
        with pytest.raises(ValueError): TrainCfg(**{'world': W, **bad}).validate()


# ---------------------------------------------------------------- M1c: the new noun in use
M1C_W = WorldCfg(n_shapes=11, new_noun=True, noun_met=2, sees_map=True, odd1=0.6, shape_foils=3)


def test_met_variants_and_lookalikes():
    w = world(M1C_W); K = w.K; new = 10
    met = K.parts_of(K.noun_met.nonzero()[:, 0])
    assert len(met) == 6 and (met[:, 0] == new).all()
    dq = met[:, 1:] != K.proto[new]
    assert (dq.sum(1) == 1).all() and dq.sum(0).tolist() == [2, 2, 2]              # two per part, one part each
    assert not Kinds(WorldCfg(n_shapes=11, new_noun=True)).noun_met.any()
    for state, want in (('typical', 0), ('met', 6), ('free', None)):
        w.set_state(0, state); n = int(w.allowed[new * NV ** NPART:].sum()) - 1     # besides the typical one
        assert n == want if want is not None else n > 6
    w.set_state(0, 'met'); ep = w.episode(3000, 0.3, 0.0, 1.0)
    T = ep['T']; dep = (T[:, 1:4] != w.proto[T[:, 0]]).any(1); vase = (T[:, 0] == new) & dep
    assert vase.sum() > 10 and w.noun_met[kind_id(T[vase])].all()
    foil = ep['roles'] == 2
    assert (foil.sum(1)[dep] == 3).float().mean() > 0.95 and (foil.sum(1)[~dep] == 0).all()
    q = (T[:, 1:4] != w.proto[T[:, 0]]).long().argmax(1)
    for b in dep.nonzero()[:200, 0].tolist():
        F = ep['objs'][b][foil[b]]
        assert len(set(F[:, 0].tolist())) == len(F) and T[b, 0] not in F[:, 0]     # different shapes, none the target's
        assert (F[:, 1 + q[b]] == T[b, 1 + q[b]]).all()                            # all with the target's departing value
    for bad in (WorldCfg(shape_foils=4), WorldCfg(shape_foils=2, two_part=0.5), WorldCfg(shape_foils=2, number=0.3)):
        with pytest.raises(ValueError): World(bad)
    with pytest.raises(ValueError): Kinds(WorldCfg(noun_met=2))


def test_adults_are_right_with_lookalikes():
    w = world(M1C_W); A = Adults(w)
    for state in ('typical', 'met', 'free'):
        w.set_state(0, state); ep = w.episode(2000, 0.3, 0.0, 1.0)
        assert (A.interpret(A.messages(ep), ep) == ep['tidx']).all()


def test_open_memory():
    from foraging.pick.think import PhraseMemory
    V = 12; m = PhraseMemory(V, 'cpu')
    tok = torch.tensor([[0, 5, 7, V], [1, 6, 8, V], [2, V, V, V]] * 20); m.hear(tok, torch.ones(len(tok), dtype=torch.bool))
    closed = {tuple(r[:d].tolist()) for r, d in zip(*[m.tree(3, 4)[k] for k in ('tok', 'depth')])}
    opened = {tuple(r[:d].tolist()) for r, d in zip(*[m.tree(3, 4, open_first=True)[k] for k in ('tok', 'depth')])}
    assert (2,) in closed and (2, 5) not in closed and (0, 6) not in closed and (0, 5, 7) in closed
    assert closed < opened and {(2, 5), (2, 6), (0, 6), (2, 5, 7), (0, 6, 8)} <= opened
    assert (5, 7) not in opened and (0, 7) not in opened                           # only first symbols open, only to what follows a first symbol


class Borrower(Scripted):
    """Says the adults' words with the late noun replaced by the first noun."""
    def speak(self, ep, idx=None, forced=None, greedy=False):
        tok, *rest = super().speak(ep); tok = torch.where(tok == self.w.S - 1, torch.zeros_like(tok), tok)
        return (tok, *rest)


def test_noun_use_on_scripted_agents():
    bat = Battery(M1C_W, 0, 'cpu', n=96); A = Adults(bat.w)
    P = bat.pools(0); assert len(P['newnoun_met']) == 6 and len(P['newnoun_held']) == 6 and len(P['newnoun1']) == 12
    good = [Scripted(bat.w, A) for _ in range(3)]
    think = lambda i, ep: (good[i].speak(ep)[0], torch.ones(len(ep['tidx'])))
    U = bat.noun_use(good, P, 0, think, [0, 1, 2])
    for pool in ('newnoun_met', 'newnoun_held'):
        for who in ('learned', 'thinking'):
            d = U[pool][who]
            assert d['own_noun'] > 0.9 and d['borrowed'] == 0 and d['right'] == 1.0 and d['lookalike_drop'] == 0 and d['switched'] is None
    bad = [Borrower(bat.w, A) for _ in range(3)]
    d = bat.noun_use(bad, P, 0, None, [0, 1, 2])['newnoun_held']['learned']
    assert d['own_noun'] == 0 and d['borrowed'] > 0.9 and d['right_lookalike'] < 0.1 and d['switched'] == 0
    row = bat.run(good, 10, 0, 'met', think=think)
    assert row['mean']['newnoun_held_own_noun_thinking'] > 0.9 and row['mean']['newnoun_held_learned'] == 1.0 and 'VASE' in summary_line(row)


def test_m1c_runs_end_to_end(tmp_path):
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=8, eval_n=40, log=4, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, updates=16)
    for name, kw in (('use_lookalikes', dict(think='think', habit=1.0, think_open=True, noun_use_at=10)), ('as_e4', {})):
        out = run(tmp_path / 'M8' / f'{name}_s0', TrainCfg(world=M1C_W, **base, **kw), 'cpu', quiet=True)
        tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'right' in l]
        assert tr[-1]['noun'] == ('met' if name == 'use_lookalikes' else 'typical')
        last = [json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines()][-1]
        for k in ('own_noun', 'borrowed', 'right', 'lookalike_drop'):
            assert f'newnoun_held_{k}_thinking' in last['mean'] and f'newnoun_met_{k}_learned' in last['mean']
    assert set(report(tmp_path / 'M8')) == {'use_lookalikes', 'as_e4'}
    assert {c: make('M1C', c, 0).world.shape_foils for c in EXPERIMENTS['M1C']} == dict(as_e4=1, use=1, use_lookalikes=3, use_lookalikes_plain=3, lookalikes_only=3)
    with pytest.raises(ValueError): TrainCfg(world=M1C_W, new_noun_at=8, naming_len=2, noun_use_at=9).validate()
    with pytest.raises(ValueError): TrainCfg(world=WorldCfg(n_shapes=11, new_noun=True, sees_map=True), new_noun_at=8, noun_use_at=20).validate()


# ---------------------------------------------------------------------------- M1d: a stream of late nouns
M1D_W = WorldCfg(n_shapes=14, late_nouns=6, sees_map=True, odd1=0.6, shape_foils=3)


def test_late_nouns_world():
    w = World(M1D_W, 'cpu', torch.Generator().manual_seed(3)); S, L = 14, 6
    assert w.K.held1[S - L:].sum() == 0 and w.K.held1.sum() == NPART * NV                 # the late nouns lose no kinds
    dep = lambda O: (O[..., 1:4] != w.proto[O[..., 0]]).any(-1)
    w.set_state(0, ['locked'] * L); ep = w.episode(4000, 0.3, 0.0, 0.6)
    assert ep['objs'][..., 0].max() == S - L - 1
    w.set_state(0, ['free', 'typical'] + ['locked'] * 4); ep = w.episode(4000, 0.3, 0.0, 0.6); sh = ep['objs'][..., 0]
    assert sh.max() == S - L + 1 and dep(ep['objs'])[sh == S - L].any() and not dep(ep['objs'])[sh == S - L + 1].any()
    assert w.allowed[kind_id(ep['objs'])].all()
    base = float((ep['T'][:, 0] == S - L + 1).float().mean())
    w.focus = (S - L + 1, 0.2); T = w.episode(4000, 0.3, 0.0, 0.6)['T']; m = T[:, 0] == S - L + 1      # the naming: more of the typical one
    assert float(m.float().mean()) > base + 0.12 and not dep(T[m]).any()
    w.focus = (S - L, 0.2); T = w.episode(4000, 0.3, 0.0, 0.6)['T']; m = T[:, 0] == S - L               # in use: its variants
    assert float(m.float().mean()) > 0.25 and float(dep(T[m]).float().mean()) > 0.6 and len(set(kind_id(T[m]).tolist())) == 13
    w.focus = None; w.set_state(0, 'free'); assert w.shape_ok.all()
    with pytest.raises(ValueError): w.set_state(0, ['free'] * 3)
    with pytest.raises(ValueError): Kinds(WorldCfg(n_shapes=11, new_noun=True, late_nouns=2))
    with pytest.raises(ValueError): Kinds(WorldCfg(n_shapes=10, late_nouns=6))
    # the adults' message picks out the target on these maps too, whatever has arrived
    A = Adults(w)
    for st in (['free', 'typical'] + ['locked'] * 4, 'free'):
        w.set_state(0, st); ep = w.episode(3000, 0.3, 0.0, 0.6)
        assert (A.interpret(A.messages(ep), ep) == ep['tidx']).all()


def test_noun_stream_schedule():
    c = TrainCfg(world=M1D_W, new_noun_at=1600, naming_len=100, noun_cycle=400, noun_model_len=100, updates=4000); c.validate(); s = Schedule(c)
    assert s.late(1599) is None and s.noun(1599) == ['locked'] * 6
    assert s.late(1600) == (0, 'naming') and s.noun(1699) == ['typical'] + ['locked'] * 5
    assert s.late(1700) == (0, 'modelling') and s.late(1800) == (0, 'use') and s.noun(1700)[0] == 'free'
    assert s.late(2000) == (1, 'naming') and s.noun(2000) == ['free', 'typical'] + ['locked'] * 4
    assert s.late(3999) == (5, 'use') and s.noun(3999) == ['free'] * 6
    assert s.arrival_checks() == [1700, 2100, 2500, 2900, 3300, 3700]
    one = make('M1D', 'late_single', 0); assert Schedule(one).arrival_checks() == [3700] and one.world.late_nouns == 1 and one.world.n_shapes == 14
    assert make('M1D', 'stream', 0).think == 'think' and make('M1D', 'stream_plain', 0).think == 'none' and make('M1D', 'stream_no_model', 0).model_share == 0
    for bad in (dict(noun_cycle=150), dict(naming_len=50, check_every=100, noun_cycle=400)):
        with pytest.raises(ValueError): TrainCfg(world=M1D_W, **{**dict(new_noun_at=1600, naming_len=100, noun_cycle=400), **bad}).validate()
    with pytest.raises(ValueError): TrainCfg(noun_cycle=400).validate()


def test_arrival_measures_on_scripted_agents():
    bat = Battery(M1D_W, 0, 'cpu', n=96); A = Adults(bat.w); S, L = 14, 6
    state = ['free', 'typical'] + ['locked'] * 4
    P = bat.pools(0, state); assert [k for k in P if k.startswith('late')] == ['late0', 'late1'] and len(P['late1']) == 12
    ep = bat.build('late1', P['late1'], 96, 0, state); assert ep['objs'][..., 0].max() == S - L + 1       # nouns not yet here stay off the map
    good = [Scripted(bat.w, A) for _ in range(3)]
    think = lambda i, ep: (good[i].speak(ep)[0], torch.ones(len(ep['tidx'])))
    U = bat.noun_use(good, P, 0, think, [0, 1, 2], pools=dict(late1=S - L + 1), noun=state)
    for who in ('learned', 'thinking'):
        d = U['late1'][who]
        assert d['own_noun'] > 0.9 and d['borrowed'] == 0 and d['right'] == 1.0 and d['lookalike_drop'] == 0 and d['name'] == 1.0

    class BorrowsLate(Scripted):                                  # says the first late noun in place of the newest
        def speak(self, ep, idx=None, forced=None, greedy=False):
            tok, *rest = super().speak(ep); tok = torch.where(tok == S - L + 1, torch.full_like(tok, S - L), tok)
            return (tok, *rest)
    bad = [BorrowsLate(bat.w, A) for _ in range(3)]
    d = bat.noun_use(bad, P, 0, None, [0, 1, 2], pools=dict(late1=S - L + 1), noun=state)['late1']['learned']
    assert d['own_noun'] == 0 and d['borrowed'] > 0.9 and d['right_lookalike'] < 0.1 and d['switched'] == 0 and d['name'] == 0
    row = bat.run(good, 10, 0, state, think=think)
    M = row['mean']; assert M['late1_own_noun_thinking'] > 0.9 and M['late1_adults'] == 1.0 and M['late0_right_learned'] == 1.0 and 'LATE1' in summary_line(row)
    assert 'late2' not in row['lexicon'] and 'late1' in row['lexicon']
    row = bat.run(good, 20, 0, ['free'] * 6, think=None, full=True); assert all(f'late{j}_own_noun_learned' in row['mean'] for j in range(6))
    row = bat.run(good, 20, 0, ['free'] * 6, think=None); assert 'late3_own_noun_learned' not in row['mean'] and 'late5_own_noun_learned' in row['mean']


def test_m1d_runs_end_to_end(tmp_path):
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=20)
    w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3)
    for name, kw in (('stream', dict(think='think', habit=1.0, think_open=True)), ('stream_plain', dict(battery_think=False))):
        out = run(tmp_path / 'M9' / f'{name}_s0', TrainCfg(world=w2, **base, **kw), 'cpu', quiet=True)
        tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'right' in l]
        assert tr[-1]['noun'] == ['free', 'free'] and [t['noun'] for t in tr if t['update'] == 10][0] == ['typical', 'locked']
        ch = {c['update']: c for c in (json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines())}
        assert ch[10]['late'] == dict(noun=0, phase='naming', arrival_test=True) and ch[16]['late']['arrival_test'] and not ch[12]['late']['arrival_test']
        assert ch[12]['late']['phase'] == 'modelling' and ch[14]['late']['phase'] == 'use' and 'late1_own_noun_learned' not in ch[10]['mean']
        assert 'late0_own_noun_learned' in ch[10]['mean'] and 'late1_own_noun_learned' in ch[16]['mean'] and 'late0_adults' in ch[10]['mean']
        f = facts(out)
        assert f['arrive0_own_noun_learned'] is not None and f['arrive1_adults'] is not None and 'late_train1_min' in f
        assert ('arrive1_own_noun_thinking' in f and f['arrive1_own_noun_thinking'] is not None) == (name == 'stream')
    assert set(report(tmp_path / 'M9')) == {'stream', 'stream_plain'}


# ---------------------------------------------------------------------------------------------------- M1e: the readers

def test_readers_score_candidates_exactly():
    """The thought's fast scoring equals the listener row by row, for the attention and the pair reader."""
    for reader in ('attention', 'pair_sum'):
        torch.manual_seed(0)
        cfg = WorldCfg(sees_map=True, odd1=0.6, reader=reader); w = world(cfg); a = Agent(w); a.eval()
        V, L = cfg.n_vocab(), cfg.max_len
        ep = w.episode(6, cfg.dev, 0.0, 0.6)
        mem = PhraseMemory(V, 'cpu'); mem.hear(Adults(w).messages(w.episode(300, cfg.dev, 0.0, 0.6)), torch.ones(300, dtype=torch.bool))
        tr = mem.tree(5, L, open_first=True); M = len(tr['tok']); assert M > 20
        lp = listener_logp_all(a.listener, ep['lis_in'], ep['tidx'], tr['tok'])
        small = listener_logp_all(a.listener, ep['lis_in'], ep['tidx'], tr['tok'], budget=1)          # one episode at a time
        assert torch.allclose(lp, small, atol=1e-4)
        for m in range(0, M, max(1, M // 15)):
            ref = a.listener(ep['lis_in'], tr['tok'][m][None].expand(6, -1))[0].log_softmax(-1).gather(1, ep['tidx'][:, None]).squeeze(1)
            assert torch.allclose(lp[:, m], ref, atol=1e-4), reader
        tok, own = think(a, ep, tr, mode='think', k=4, half=False)
        assert tok.shape == (6, L) and ((own >= 0) & (own <= 1)).all()
        tok, _ = think(a, ep, tr, mode='think', k=0, beta=0.0, half=False)
        cands = {tuple(t.tolist()) for t in tr['tok']}; best = lp.max(1).values
        for e in range(6):
            own_lp = a.listener(ep['lis_in'][e:e + 1], tok[e:e + 1])[0].log_softmax(-1)[0, ep['tidx'][e]]
            assert own_lp >= best[e] - 1e-2 or tuple(tok[e].tolist()) not in cands


def test_readers_ignore_what_follows_stop_and_hear_silence():
    for reader in ('attention', 'pair_sum'):
        torch.manual_seed(1)
        cfg = WorldCfg(reader=reader); w = world(cfg); a = Agent(w); a.eval(); V, L = cfg.n_vocab(), cfg.max_len
        ep = w.episode(5, cfg.dev, 0.0, 0.6)
        tok = torch.full((5, L), V); tok[:, 0] = 3; tok[:, 1] = 11
        junk = tok.clone(); junk[:, 3:] = 7                                     # symbols after the STOP at position 2
        l1, v1 = a.listener(ep['lis_in'], tok); l2, v2 = a.listener(ep['lis_in'], junk)
        assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)
        ls, vs = a.listener(ep['lis_in'], torch.full((5, L), V))                # silence
        assert torch.isfinite(ls).all() and torch.isfinite(vs).all()
        if reader == 'pair_sum': assert (ls == 0).all()                         # nothing said: equal scores
        one = a.listener(ep['lis_in'][:1], tok[:1])[0]                           # a row does not depend on its batch
        assert torch.allclose(one, l1[:1], atol=1e-5)
    with pytest.raises(ValueError): world(WorldCfg(reader='slots'))


def test_pair_reader_reads_a_modifier_the_same_after_any_noun():
    """What the pair reader adds for (part word, value word) does not depend on the noun in front."""
    torch.manual_seed(2)
    cfg = WorldCfg(reader='pair_sum'); w = world(cfg); a = Agent(w); a.eval(); V, L = cfg.n_vocab(), cfg.max_len
    ep = w.episode(4, cfg.dev, 0.0, 0.6); S = cfg.n_shapes
    def lg(*sym):
        t = torch.full((4, L), V); t[:, :len(sym)] = torch.tensor(sym); return a.listener(ep['lis_in'], t)[0]
    for n1, n2 in ((0, 5), (2, 9)):
        last1 = lg(n1, S, S + 4) - lg(n1, S); last2 = lg(n2, S, S + 4) - lg(n2, S)
        assert torch.allclose(last1, last2, atol=1e-4)
    assert torch.allclose(a.listener(ep['lis_in'], torch.full((4, L), V))[0], torch.zeros(4, cfg.n_obj))


def test_m1e_runs_end_to_end(tmp_path):
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=14, think='think', habit=1.0, think_open=True)
    for reader in ('attention', 'pair_sum'):
        w2 = WorldCfg(n_shapes=14, late_nouns=1, sees_map=True, odd1=0.6, shape_foils=3, reader=reader)
        out = run(tmp_path / 'M10' / f'{reader}_s0', TrainCfg(world=w2, **base), 'cpu', quiet=True)
        ch = {c['update']: c for c in (json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines())}
        assert ch[10]['late']['arrival_test'] and 'late0_own_noun_thinking' in ch[10]['mean'] and 'late0_adults' in ch[10]['mean']
        assert json.loads((out / 'config.json').read_text())['world']['reader'] == reader
        f = facts(out); assert f['arrive0_own_noun_thinking'] is not None


# ---------------------------------------------------------------------------------------------------- M1f: memory readers

import copy
from foraging.pick.train import remember_update


def _filled(reader, seed=0, n=600):
    """An agent with a memory reader whose store holds n adults' messages about their targets."""
    torch.manual_seed(seed)
    cfg = WorldCfg(sees_map=True, odd1=0.6, reader=reader); w = world(cfg); a = Agent(w); a.eval()
    ep = w.episode(n, cfg.dev, 0.0, 0.6)
    a.listener.remember(Adults(w).messages(ep), w.features(ep['T']))
    return cfg, w, a


def test_memory_store_arithmetic():
    torch.manual_seed(0)
    cfg = WorldCfg(reader='memory'); w = world(cfg); a = Agent(w); L = a.listener; V = cfg.n_vocab(); S = cfg.n_shapes; Lm = cfg.max_len
    assert torch.allclose(L.base(), L.unif) and torch.allclose(L.unif @ L.gm, torch.ones(L.G))   # empty: the average is uniform
    O = torch.tensor([[0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [2, 0, 3, 0, 0]])
    f = w.features(O)
    tok = torch.full((3, Lm), V); tok[0, :3] = torch.tensor([0, S, S + 3]); tok[1, 0] = 0; tok[2, :3] = torch.tensor([2, S + 1, S + 4])
    tok[1, 2] = 7                                                            # after a STOP: not remembered
    v0 = L.version; L.remember(tok, f); assert L.version == v0 + 1
    assert L.w_cnt[0] == 2 and L.w_cnt[S] == 1 and L.w_cnt[2] == 1 and L.w_cnt[7] == 0 and L.a_cnt == 3
    assert L.p_cnt[0 * V + S] == 1 and L.p_cnt[S * V + S + 3] == 1 and L.p_cnt[2 * V + S + 1] == 1 and L.p_cnt.sum() == 4
    assert torch.allclose(L.w_sum[0], f[0] + f[1]) and torch.allclose(L.a_sum, f.sum(0))
    R, kf, sharp, mask, sym = L.keys(tok)
    assert R.shape == (3, 2 * Lm, L.F) and torch.allclose(R @ L.gm, torch.ones(3, 2 * Lm, L.G), atol=1e-6)   # shares per group
    base = L.base()
    assert torch.allclose(R[0, 0], base) and torch.allclose(R[0, 1], (f[0] + f[1] + base) / 3)                # start; word 0
    assert torch.allclose(R[0, 1 + Lm], (f[0] + base) / 2)                                                    # pair (0, S)
    assert mask[0].tolist() == [True] + [True] * 3 + [False] * (Lm - 3) + [True] * 2 + [False] * (Lm - 3)
    assert mask[1].tolist() == [True, True] + [False] * (2 * Lm - 2)
    assert kf[0, 0, 1] == 1 and kf[0, 1, 2] == 1 and kf[0, 1 + Lm, 3] == 1 and torch.isclose(kf[0, 1, 0], torch.log1p(torch.tensor(2.)))
    assert kf[0, 2, 4 + 1] == 1 and kf[0, 1 + Lm, 4 + 1] == 1                                                 # positions: word 1, pair (0, 1)
    assert sym[0, 1].tolist() == [V + 1, 0] and sym[0, 1 + Lm].tolist() == [0, S]
    never = torch.full((1, Lm), V); never[0, 0] = 9
    assert torch.allclose(L.keys(never)[0][0, 1], base)                                                       # a word never heard brings back the average
    L.fade(0.5); assert L.w_cnt[0] == 1 and torch.allclose(L.w_sum[0], (f[0] + f[1]) / 2) and L.a_cnt == 1.5
    assert torch.allclose(L.keys(tok)[0][0, 1], ((f[0] + f[1]) / 2 + L.base()) / 2)
    L.remember(tok[:0], f[:0]); assert L.a_cnt == 1.5


def test_memory_reader_never_sees_which_symbol_or_shape():
    """Relabelling symbols (in the store and the message) or shapes (in the store and on the map) changes nothing
    for 'memory'; with 'memory_raw' it does."""
    for reader in ('memory', 'memory_raw'):
        cfg, w, a = _filled(reader); L = a.listener; V = cfg.n_vocab(); S = cfg.n_shapes
        ep = w.episode(40, cfg.dev, 0.0, 0.6); tok = Adults(w).messages(ep)
        tok[:5] = torch.randint(0, V, (5, cfg.max_len))                     # and some odd messages
        base = L(ep['lis_in'], tok)[0]
        g = torch.Generator().manual_seed(1); pi = torch.randperm(V, generator=g)
        L2 = copy.deepcopy(L)
        L2.w_sum[pi] = L.w_sum.clone(); L2.w_cnt[pi] = L.w_cnt.clone()
        pk = (pi[:, None] * V + pi[None, :]).flatten()
        L2.p_sum[pk] = L.p_sum.clone(); L2.p_cnt[pk] = L.p_cnt.clone()
        tok2 = torch.where(tok == V, tok, pi[tok.clamp_max(V - 1)])
        same_sym = torch.allclose(L2(ep['lis_in'], tok2)[0], base, atol=1e-4)
        sg = torch.randperm(S, generator=g); cols = torch.arange(L.F); cols[:S] = sg   # new column c takes old column cols[c]
        L3 = copy.deepcopy(L)
        for b in ('w_sum', 'p_sum'): getattr(L3, b).copy_(getattr(L, b)[:, cols])
        L3.a_sum.copy_(L.a_sum[cols])
        same_shape = torch.allclose(L3(ep['lis_in'][..., cols], tok)[0], base, atol=1e-4)
        if reader == 'memory': assert same_sym and same_shape
        else: assert not same_sym and not same_shape
        p = torch.randperm(cfg.n_obj, generator=g)                           # object order: the scores follow the objects
        assert torch.allclose(L(ep['lis_in'][:, p], tok)[0], base[:, p], atol=1e-4)


def test_memory_reader_scores_candidates_exactly():
    for reader in ('memory', 'memory_raw'):
        cfg, w, a = _filled(reader, seed=2); V, Lm = cfg.n_vocab(), cfg.max_len
        ep = w.episode(6, cfg.dev, 0.0, 0.6)
        mem = PhraseMemory(V, 'cpu'); mem.hear(Adults(w).messages(w.episode(300, cfg.dev, 0.0, 0.6)), torch.ones(300, dtype=torch.bool))
        tr = mem.tree(5, Lm, open_first=True); M = len(tr['tok']); assert M > 20
        lp = listener_logp_all(a.listener, ep['lis_in'], ep['tidx'], tr['tok'])
        assert torch.allclose(lp, listener_logp_all(a.listener, ep['lis_in'], ep['tidx'], tr['tok'], budget=1), atol=1e-4)
        for m in range(0, M, max(1, M // 15)):
            ref = a.listener(ep['lis_in'], tr['tok'][m][None].expand(6, -1))[0].log_softmax(-1).gather(1, ep['tidx'][:, None]).squeeze(1)
            assert torch.allclose(lp[:, m], ref, atol=1e-4), reader
        tok, own = think(a, ep, tr, mode='think', k=4, half=False)
        assert tok.shape == (6, Lm) and ((own >= 0) & (own <= 1)).all()
        # a row alone = the same row in a batch with longer messages (the batch's longest message sets how many keys there are)
        t = torch.full((6, Lm), V); t[:, 0] = 3; t[0, :6] = torch.tensor([1, 2, 3, 4, 5, 6])
        both = a.listener(ep['lis_in'], t)[0]
        assert torch.allclose(a.listener(ep['lis_in'][1:2], t[1:2])[0], both[1:2], atol=1e-5)
        junk = t.clone(); junk[1:, 2:] = 7; junk[1:, 1] = V                 # symbols after a STOP
        assert torch.allclose(a.listener(ep['lis_in'], junk)[0], both, atol=1e-5)
        sil = a.listener(ep['lis_in'], torch.full((6, Lm), V))
        assert torch.isfinite(sil[0]).all() and torch.isfinite(sil[1]).all()


def test_remember_update_stores_only_understood_episodes():
    torch.manual_seed(4)
    cfg = WorldCfg(reader='memory'); w = world(cfg); agents = [Agent(w) for _ in range(4)]; V = cfg.n_vocab()
    for a in agents: a.listener.remember(torch.full((1, cfg.max_len), V), w.features(w.episode(1, 0.3, 0.0, 0.6)['T']))
    ep = w.episode(12, cfg.dev, 0.0, 0.6); tok = Adults(w).messages(ep)
    listeners = [1, 2, 3]; owner = torch.arange(12) * 3 // 12
    act = ep['tidx'].clone(); act[[0, 5, 6, 11]] = (act[[0, 5, 6, 11]] + 1) % cfg.n_obj   # four wrong picks
    before = [copy.deepcopy(a.listener) for a in agents]
    remember_update(agents, listeners, owner, act, ep, tok, 0.5)
    assert torch.allclose(agents[0].listener.a_cnt, before[0].a_cnt * 0.5)     # the speaker only fades
    for m, j in enumerate(listeners):
        right = [i for i in range(12) if owner[i] == m and i not in (0, 5, 6, 11)]
        L, B0 = agents[j].listener, before[j]
        assert torch.allclose(L.a_cnt, B0.a_cnt * 0.5 + len(right))
        assert torch.allclose(L.a_sum, B0.a_sum * 0.5 + w.features(ep['T'][right]).sum(0))
        nouns = tok[right, 0]
        assert torch.allclose(L.w_cnt, B0.w_cnt * 0.5 + torch.bincount(tok[right][(tok[right] != V).long().cumprod(1).bool()], minlength=V)[:V].float())
        for i in right: assert L.w_sum[tok[i, 0]] @ w.features(ep['T'][i]) >= 1          # the noun remembers its target


def test_m1f_runs_end_to_end(tmp_path):
    torch.set_num_threads(2)
    from foraging.pick.train import load
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=16, think='think', habit=1.0, think_open=True, recall_half_life=50)
    for reader in ('memory', 'memory_raw'):
        w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, reader=reader)
        out = run(tmp_path / 'M11' / f'{reader}_s0', TrainCfg(world=w2, **base), 'cpu', quiet=True)
        ch = {c['update']: c for c in (json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines())}
        assert ch[10]['late']['arrival_test'] and 'late0_own_noun_thinking' in ch[10]['mean']
        assert facts(out)['arrive1_own_noun_thinking'] is not None
        for j, u in ((0, 10), (1, 16)):
            assert torch.load(out / f'agents_arrival{j}.pt', weights_only=False)['update'] == u
        agents, cfg, world_, ck = load(out)
        sd = torch.load(out / 'agents.pt', weights_only=False)['agents']
        for a, d in zip(agents, sd):                                             # the stores came back with the agents
            assert a.listener.a_cnt > 20 and a.listener.w_cnt.sum() > 20 and torch.equal(a.listener.p_sum, d['listener.p_sum'])
        # nouns the adults use: what they bring back is mostly their shape
        S = cfg.world.n_shapes
        sh = agents[1].listener.w_sum[:8, :S]; assert (sh.diagonal() / sh.sum(1).clamp_min(1e-9)).mean() > 0.5
        # a check does not change the stores
        before = [a.listener.state_dict() for a in copy.deepcopy(agents)]
        bat = Battery(cfg.world, cfg.seed, 'cpu', 40)
        bat.run(agents, 16, 0, ['free', 'free'])
        for a, b in zip(agents, before):
            for k in ('w_sum', 'p_sum', 'a_cnt'): assert torch.equal(a.listener.state_dict()[k], b[k])


def test_remember_update_keeps_a_sample():
    torch.manual_seed(5)
    cfg = WorldCfg(reader='memory'); w = world(cfg); agents = [Agent(w) for _ in range(4)]
    ep = w.episode(4000, cfg.dev, 0.0, 0.6); tok = Adults(w).messages(ep)
    listeners = [1, 2, 3]; owner = torch.arange(4000) * 3 // 4000; act = ep['tidx'].clone()
    st = torch.get_rng_state()
    remember_update(agents, listeners, owner, act, ep, tok, 1.0)             # keep = 1: everything, and nothing is drawn
    assert torch.equal(torch.get_rng_state(), st) and sum(float(agents[j].listener.a_cnt) for j in listeners) == 4000
    agents = [Agent(w) for _ in range(4)]
    remember_update(agents, listeners, owner, act, ep, tok, 1.0, keep=0.1)
    n = sum(float(agents[j].listener.a_cnt) for j in listeners); assert 300 < n < 500
    agents = [Agent(w) for _ in range(4)]
    remember_update(agents, listeners, owner, act, ep, tok, 1.0, keep=1e-9); assert sum(float(a.listener.a_cnt) for a in agents) == 0
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError): TrainCfg(recall_keep=bad).validate()
    from foraging.pick.experiments import make
    for c in ('memory', 'memory_small', 'memory_raw', 'memory_long'): make('M1F', c, 0).validate()


# ---------------------------------------------------------------- 9 Dec: the cheaper thought (think_top)
def test_cheaper_thought_with_every_phrase_is_the_full_thought():
    for reader in ('last', 'memory'):
        if reader == 'memory': cfg, w, a = _filled(reader, seed=3)
        else:
            torch.manual_seed(3); cfg = WorldCfg(sees_map=True, odd1=0.6); w = world(cfg); a = Agent(w); a.eval()
        V, L = cfg.n_vocab(), cfg.max_len
        mem = PhraseMemory(V, 'cpu'); mem.hear(Adults(w).messages(w.episode(300, cfg.dev, 0.0, 0.6)), torch.ones(300, dtype=torch.bool))
        tr = mem.tree(5, L); M = len(tr['tok']); assert M > 20
        ep = w.episode(40, cfg.dev, 0.0, 0.6); ix = torch.tensor([1, 4, 5, 9, 20, 33])
        for idx in (None, ix):
            torch.manual_seed(7); full, own_f = think(a, ep, tr, k=8, idx=idx, half=False)
            for top in (M, M + 50):
                torch.manual_seed(7); cheap, own_c = think(a, ep, tr, k=8, idx=idx, half=False, top=top)
                assert torch.equal(full, cheap) and torch.allclose(own_f, own_c)
        # scoring in small chunks gives the same thought
        torch.manual_seed(7); a1, o1 = think(a, ep, tr, k=8, half=False, top=12)
        torch.manual_seed(7); a2, o2 = think(a, ep, tr, k=8, half=False, top=12, top_rows=25)
        assert torch.equal(a1, a2) and torch.allclose(o1, o2)
        # few phrases: the message is the greedy one, a sample, or one of the speaker's 3 likeliest phrases
        torch.manual_seed(7); out, _ = think(a, ep, tr, k=8, half=False, top=3)
        ctx = a.speaker.see(ep['spk_in'], ep['map_feats'], ep['map_mask'])
        sel = speaker_logp_tree(a.speaker, ctx, tr).topk(3, 1).indices
        torch.manual_seed(7); S = torch.stack([a.speaker(ctx, greedy=True)[0]] + [a.speaker(ctx)[0] for _ in range(8)], 1)
        for e in range(len(out)):
            allowed = {tuple(t.tolist()) for t in S[e]} | {tuple(tr['tok'][m].tolist()) for m in sel[e]}
            assert tuple(out[e].tolist()) in allowed
        # samples_only and random_phrase ignore top
        torch.manual_seed(7); x = think(a, ep, tr, mode='samples_only', k=8, half=False)[0]
        torch.manual_seed(7); y = think(a, ep, tr, mode='samples_only', k=8, half=False, top=3)[0]
        assert torch.equal(x, y)


def test_think_top_config():
    W = WorldCfg(sees_map=True)
    TrainCfg(world=W, think='think', think_top=64).validate()
    for bad in (dict(think='think', think_top=-1), dict(think='samples_only', think_top=8), dict(think_top=8)):
        with pytest.raises(ValueError): TrainCfg(**{'world': W, **bad}).validate()
    for name in ('memory', 'memory_small'):
        a, b = dict(EXPERIMENTS['M1F'][name]), dict(EXPERIMENTS['M1F2'][name])
        assert b.pop('think_top') == 64 and a == b and a.get('think_top', 0) == 0
    assert TrainCfg().think_top == 0


# ---------------------------------------------------------------- 9 Dec: M1g, the memory speaker
def test_m1g_config_and_a_speaker_that_always_thinks(tmp_path):
    from foraging.pick.train import norm
    assert torch.equal(norm(torch.randn(5), torch.zeros(5)), torch.zeros(5))
    for name, share in (('no_prior', 0.25), ('memory_speaker', 1.0)):
        a, b = dict(EXPERIMENTS['M1F']['memory']), dict(EXPERIMENTS['M1G'][name])
        assert b.pop('think_beta') == 0.0 and b.pop('think_top') == 0 and b.pop('think_len') == 3
        assert b.pop('think_share', 0.25) == share and b.pop('think_chunk', 256 if share == 1.0 else 0) == (256 if share == 1.0 else 0) and a == b
        make('M1G', name, 0).validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=6, eval_n=48, log=3, think_k=4, think_refresh=2,
                think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, recall_half_life=20, recall_keep=0.05)
    W = WorldCfg(sees_map=True, odd1=0.6, reader='memory')
    out = run(tmp_path / 'M9' / 'always_s0', TrainCfg(world=W, updates=12, **base), 'cpu', quiet=True)
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'right' in l]
    assert tr[-1]['thought'] > 0.9 and all(x == x for r in tr for x in r.values() if isinstance(x, float))      # always thinks; no NaN
    sd = torch.load(out / 'agents.pt', weights_only=False)['agents']
    assert all(torch.isfinite(v).all() for a in sd for v in a.values() if v.is_floating_point())


def test_slow_store_anchor():
    """M1h: what the words were long used for.  The adults' phrase fits its target, a borrowed noun does not, an
    unheard key is neutral, and shared and per-episode candidates give the same numbers."""
    from foraging.pick.recall import SlowStore
    torch.manual_seed(0)
    W = WorldCfg(n_shapes=10, sees_map=True, odd1=0.6); w = World(W, 'cpu', torch.Generator().manual_seed(1)); ad = Adults(w)
    S, V = W.n_shapes, W.n_vocab(); st = SlowStore(S, V)
    assert torch.equal(st.anchor(torch.tensor([[0, V, V]]), torch.eye(W.feat)[:1]), torch.zeros(1, 1))   # nothing remembered: 0
    ep = w.episode(2048, 0.3, 0.0, 0.6); r = torch.arange(2048)
    st.remember(ad.messages(ep), ep['lis_in'][r, ep['tidx']])
    ep = w.episode(64, 1.0, 0.0, 1.0, all_foils=True); tf = ep['spk_in'][:, :W.feat]; tok = ad.messages(ep)
    wrong = tok.clone(); wrong[:, 0] = (tok[:, 0] + 1) % S                                # another noun, the same modifier
    a, b = st.anchor(tok[:, None], tf)[:, 0], st.anchor(wrong[:, None], tf)[:, 0]
    assert (a > b).float().mean() > 0.95 and a.mean() > 3
    shared = st.anchor(tok[:5], tf[:5]); per = st.anchor(tok[:5][None].expand(5, -1, -1).contiguous(), tf[:5])
    assert torch.allclose(shared, per, atol=1e-5)
    empty = torch.full((1, W.max_len), V); assert torch.equal(st.anchor(empty, tf[:3]), torch.zeros(3, 1))
    unheard = torch.full((1, W.max_len), V); unheard[0, 0] = V - 1                        # a spare symbol never said
    assert torch.allclose(st.anchor(unheard, tf[:3]), torch.zeros(3, 1), atol=1e-3)
    st.fade(0.5); assert torch.allclose(st.anchor(tok[:5], tf[:5]), shared, atol=0.2)    # fading keeps the shares (but for the pseudo-count)


def test_m1h_config_and_an_anchored_run(tmp_path):
    a, b = dict(EXPERIMENTS['M1G']['memory_speaker']), dict(EXPERIMENTS['M1H']['memory_speaker_anchor'])
    assert b.pop('anchor') == 0.1 and a == b
    make('M1H', 'memory_speaker_anchor', 0).validate()
    with pytest.raises(ValueError): TrainCfg(anchor=0.1).validate()                      # needs a thinking speaker
    with pytest.raises(ValueError): TrainCfg(world=WorldCfg(sees_map=True), think='think', anchor=0.1, anchor_keep=0).validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=6, eval_n=48, log=3, think_k=4, think_refresh=2,
                think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, recall_half_life=20,
                recall_keep=0.05, anchor=0.1, anchor_keep=0.2)
    W = WorldCfg(sees_map=True, odd1=0.6, reader='memory')
    out = run(tmp_path / 'M9' / 'anchor_s0', TrainCfg(world=W, updates=12, **base), 'cpu', quiet=True)
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'right' in l]
    assert tr[-1]['thought'] > 0.9 and all(x == x for r in tr for x in r.values() if isinstance(x, float))
    ck = torch.load(out / 'agents.pt', weights_only=False)
    assert len(ck['slow']) == 5 and all(s['a_cnt'] > 0 for s in ck['slow'])               # the slow stores fill and are saved
    assert all(torch.isfinite(v).all() for a in ck['agents'] for v in a.values() if v.is_floating_point())


def test_grid_world_and_forager():
    from foraging.pick import grid as G
    torch.manual_seed(0)
    g = G.Grid('cpu', torch.Generator().manual_seed(0))
    for rad in (2, 4, 6):
        p = g.place(64, 8, rad)
        assert ((p - G.SIZE // 2).abs().max(-1).values <= rad).all()
        assert all(len({tuple(x) for x in row.tolist()}) == 8 for row in p)                 # 8 distinct cells
        assert not ((p >= G.HOME_LO) & (p <= G.HOME_HI)).all(-1).any()                     # none at home
    assert G.radius_at(0, 400) == 2 and G.radius_at(400, 400) == 6 and G.radius_at(10 ** 6, 400) == 6
    fit = torch.softmax(torch.randn(64, 8), -1); tidx = torch.randint(8, (64,)); owner = torch.arange(64) * 2 // 64
    fs = [G.GridForager(), G.GridForager()]
    d = g.rollout(fs, owner, fit, tidx, torch.full((64,), 0.5), 6, T=30)
    T = d['r'].shape[0]
    assert d['view'].shape == (T, 64, G.NCH, G.VIEW, G.VIEW) and ((d['picked'] >= -1) & (d['picked'] < 8)).all()
    # the view shows an object's fit exactly where the object is: the fit channel is nonzero only on object cells
    assert ((d['view'][:, :, 3] > 0) <= (d['view'][:, :, 2] > 0)).all()
    # the rewards: a pick of the right object +1, of a wrong one -0.5, nothing in time -0.5; plus -0.01 per live tick
    final = d['r'].sum(0) - G.R_TICK * d['alive'].sum(0)
    exp = torch.where(d['picked'] == tidx, 1.0, -0.5)
    assert torch.allclose(final, exp, atol=1e-5)
    # replay gives back the rollout's log-probabilities
    ix = torch.arange(10)
    lp, ent, v = G.replay(fs[0], d, ix[owner[ix] == 0])
    sel = ix[owner[ix] == 0]; al = d['alive'][:, sel] > 0
    assert torch.allclose(lp[al], d['lp'][:, sel][al], atol=1e-5) and torch.allclose(v[al], d['v'][:, sel][al], atol=1e-5)


def test_g1_config_and_a_grid_run(tmp_path):
    a, b = dict(EXPERIMENTS['M1H']['memory_speaker_anchor']), dict(EXPERIMENTS['G1']['grid_memory'])
    assert b.pop('grid') is True and b.pop('think_top') == 64 and b.pop('think_cost') == 0.05 and b.pop('updates') == 6000
    a.pop('think_top'); a.pop('updates'); assert a == b                                        # everything else as M1H
    make('G1', 'grid_memory', 0).validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=6, eval_n=48, log=3, think_k=4, think_refresh=2,
                think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, recall_half_life=20,
                recall_keep=0.05, anchor=0.1, anchor_keep=0.2, think_top=8, think_cost=0.05, grid=True, grid_ramp=6, grid_T=12)
    W = WorldCfg(sees_map=True, odd1=0.6, reader='memory')
    out = run(tmp_path / 'G9' / 'grid_s0', TrainCfg(world=W, updates=12, **base), 'cpu', quiet=True)
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'right' in l]
    assert all(k in tr[-1] for k in ('grid_none', 'grid_ticks', 'understood', 'radius')) and tr[-1]['radius'] == 6
    assert all(x == x for r in tr for x in r.values() if isinstance(x, float))
    ck = torch.load(out / 'agents.pt', weights_only=False)
    assert len(ck['foragers']) == 5 and len(ck['slow']) == 5
    assert all(torch.isfinite(v).all() for f in ck['foragers'] for v in f.values() if v.is_floating_point())


def test_clip_loss_survives_an_impossible_action():
    from foraging.pick.train import clip_loss
    lp_old = torch.tensor([-150.0, -1.0, -2.0]); lp = torch.tensor([-1.0, -1.1, -150.0], requires_grad=True)
    adv = torch.tensor([1.0, -1.0, 2.0]); mask = torch.tensor([0.0, 1.0, 1.0])            # the first row is masked
    l = clip_loss(lp, lp_old, adv, mask); l.backward()
    assert torch.isfinite(l) and torch.isfinite(lp.grad).all()
    a = clip_loss(torch.tensor([-1.1, -2.0]), torch.tensor([-1.0, -2.2]), torch.tensor([1.0, -1.0]), torch.ones(2))
    r = torch.tensor([-0.1, 0.2]).exp(); ref = -torch.min(r * torch.tensor([1.0, -1.0]), r.clamp(0.8, 1.2) * torch.tensor([1.0, -1.0])).mean()
    assert torch.allclose(a, ref)                                                         # within the cap: PPO as before


def test_n1_resume_with_a_newborn(tmp_path):
    """N1: carry on from a grid run's checkpoint with slot 0 replaced by a newborn, taught by the others."""
    from foraging.pick import grid as G
    g = G.Grid('cpu', torch.Generator().manual_seed(0))
    pos = g.place(64, 8, torch.tensor([2] * 32 + [6] * 32))
    assert ((pos[:32] - G.SIZE // 2).abs().max(-1).values <= 2).all() and len({tuple(p) for p in pos[0].tolist()}) == 8
    assert ((pos[32:] - G.SIZE // 2).abs().max(-1).values > 2).any()
    a = dict(EXPERIMENTS['N1']['newborn']); assert a.pop('resume').endswith('G1/grid_memory_s0') and a.pop('newborn_slots') == [0]
    assert a.pop('updates') == 7500; b = dict(EXPERIMENTS['G1']['grid_memory']); b.pop('updates'); assert a == b
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=6, eval_n=48, log=3, think_k=4, think_refresh=2,
                think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, recall_half_life=20,
                recall_keep=0.05, anchor=0.1, anchor_keep=0.2, think_top=8, think_cost=0.05, grid=True, grid_ramp=6, grid_T=12)
    W = WorldCfg(sees_map=True, odd1=0.6, reader='memory')
    first = run(tmp_path / 'G9' / 'grid_s0', TrainCfg(world=W, updates=12, **base), 'cpu', quiet=True)
    old = torch.load(first / 'agents.pt', weights_only=False)
    out = run(tmp_path / 'N9' / 'nb_s0', TrainCfg(world=W, updates=24, resume=str(first), newborn_slots=[0], **base), 'cpu', quiet=True)
    lines = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
    assert lines[0] == dict(update=12, event='newborn', slot=0)
    tr = [r for r in lines if 'right' in r]; assert tr[0]['update'] == 15 and tr[-1]['update'] == 24
    assert tr[-1]['ages'][0] == 11 and tr[-1]['ages'][1] == 23                  # the newborn, and a founder
    ck = torch.load(out / 'agents.pt', weights_only=False); assert ck['birth'][0] == 12 and ck['update'] == 24
    checks = [json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines()]
    assert checks[0]['adults'] == [1, 2, 3, 4]                                 # the newborn is not yet one of the elders
    with pytest.raises(ValueError): TrainCfg(world=W, updates=24, newborn_slots=[0], **base).validate()


def test_g2_generations_from_a_late_start(tmp_path):
    """G2: the life cycle starts at turnover_from; before it the run is a plain community."""
    a = dict(EXPERIMENTS['G2']['generations']); assert (a.pop('think_cost'), a.pop('turnover'), a.pop('turnover_from'), a.pop('updates')) == (1e-3, 450, 4000, 9000)
    b = dict(EXPERIMENTS['G1']['grid_memory']); b.pop('think_cost'); b.pop('updates'); assert a == b
    make('G2', 'generations', 0).validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=4, eval_n=48, log=2, think_k=4, think_refresh=2,
                think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, recall_half_life=20,
                recall_keep=0.05, anchor=0.1, anchor_keep=0.2, think_top=8, grid=True, grid_ramp=6, grid_T=12)
    W = WorldCfg(sees_map=True, odd1=0.6, reader='memory')
    with pytest.raises(ValueError): TrainCfg(world=W, updates=20, turnover_from=10, **base).validate()          # needs turnover
    with pytest.raises(ValueError): TrainCfg(world=W, updates=20, turnover=4, turnover_from=5, **base).validate()   # before adulthood (9)
    out = run(tmp_path / 'G9' / 'gen_s0', TrainCfg(world=W, updates=20, turnover=4, turnover_from=12, **base), 'cpu', quiet=True)
    ev = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'event' in l]
    assert [(e['update'], e['slot']) for e in ev] == [(12, 0), (16, 1)]
    checks = [json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines()]
    assert 'stages' not in checks[1] or checks[1]['adults'] == [0, 1, 2, 3, 4]     # before 12: no life cycle (all are adults to the battery)
    assert checks[-1]['adults'] == [2, 3, 4]                                         # at 20: the two newborns are not


# ---------------------------------------------------------------------------------------------------- 11 Dec: E5M, the audience

def test_think_audience():
    """The audience-scored thought: with the own listener as the audience it is the ordinary thought; it needs top > 0."""
    torch.manual_seed(0)
    cfg = WorldCfg(sees_map=True, odd1=0.6); w = world(cfg); a, b = Agent(w), Agent(w); a.eval(); b.eval()
    ep = w.episode(12, cfg.dev, 0.0, 0.6)
    mem = PhraseMemory(cfg.n_vocab(), 'cpu'); mem.hear(Adults(w).messages(w.episode(300, cfg.dev, 0.0, 0.6)), torch.ones(300, dtype=torch.bool))
    tr = mem.tree(3, cfg.max_len, open_first=True)
    torch.manual_seed(1); t0, _ = think(a, ep, tr, 'think', k=4, half=False, top=8)
    torch.manual_seed(1); t1, _ = think(a, ep, tr, 'think', k=4, half=False, top=8, audience=[a.listener])
    assert torch.equal(t0, t1)
    for rule in ('mean', 'min'):
        torch.manual_seed(1); t2, own = think(a, ep, tr, 'think', k=4, half=False, top=8, audience=[a.listener, b.listener], audience_rule=rule)
        assert t2.shape == t0.shape and ((own >= 0) & (own <= 1)).all()
    with pytest.raises(ValueError): think(a, ep, tr, 'think', k=4, half=False, top=0, audience=[b.listener])


def test_e5m_emergence_runs(tmp_path):
    """E5M: holistic adults (who also name the late nouns), no adults (late nouns unnamed), and the plain control."""
    for c in ('holistic', 'no_adults', 'holistic_plain'):
        cfg = make('E5M', c, 0); assert (cfg.turnover, cfg.bottleneck, cfg.think_cost, cfg.grid, cfg.updates) == (450, 0.5, 1e-3, False, 9000)
    assert make('E5M', 'no_adults', 0).adults == 'none' and make('E5M', 'holistic_plain', 0).think == 'none'
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=22, turnover=4, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, reader='memory')
    for name, kw in (('holistic', dict(T, adults='holistic')), ('no_adults', dict(T, adults='none')), ('holistic_plain', dict(adults='holistic', battery_think=False))):
        out = run(tmp_path / 'E9' / f'{name}_s0', TrainCfg(world=w2, **base, **kw), 'cpu', quiet=True)
        tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
        assert [e['update'] for e in tr if 'event' in e] == [9, 13, 17, 21]
        assert tr[-1]['noun'] == ['free', 'free']
        sc = {t['update']: t['scripted'] for t in tr if 'scripted' in t}
        if name == 'no_adults': assert max(sc.values()) == 0                    # nobody speaks for the agents, nobody names
        else: assert sc[8] > 0 or sc[10] > 0                                     # the holistic adults name late noun 0


def test_b1_audience_in_training(tmp_path):
    """B1: the thought judged by the others' listeners, in training and in the battery."""
    c = make('B1', 'audience', 0); assert (c.think_audience, c.think_cost, c.think_top, c.grid, c.updates) == ('mean', 0.05, 64, False, 2000)
    with pytest.raises(ValueError): TrainCfg(think='think', think_top=0, think_audience='mean').validate()
    with pytest.raises(ValueError): TrainCfg(think='think', think_top=8, think_audience='max').validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=4, eval_n=40, log=2, think_k=4, think_refresh=2,
                think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, recall_half_life=20,
                recall_keep=0.05, anchor=0.1, anchor_keep=0.2, think_top=8, think_cost=0.05, think_audience='mean', updates=12)
    out = run(tmp_path / 'B9' / 'aud_s0', TrainCfg(world=WorldCfg(sees_map=True, odd1=0.6, reader='memory'), **base), 'cpu', quiet=True)
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if 'right' in l]
    assert tr[-1]['thought'] > 0


def test_e6a_audience_emergence():
    """E6A: E5M with the thought judged by the other agents' listeners, nothing else changed."""
    from dataclasses import asdict
    for c in ('no_adults', 'holistic'):
        a, b = asdict(make('E6A', c, 0)), asdict(make('E5M', c, 0))
        assert a['think_audience'] == 'mean' and b['think_audience'] == ''
        assert {k for k in a if a[k] != b[k]} == {'think_audience'}


def test_e6b_familiarity_and_partner():
    """E6B pieces: the familiarity tally ignores what follows STOP and counts per kind; a partner starts as the self."""
    from foraging.pick.empathy import Familiarity, Partner
    from foraging.pick.agents import Agent
    torch.manual_seed(0)
    V = 28; f = Familiarity(10, V, 'cpu', half_life=1e9, buckets=4096)
    a = torch.tensor([[3, 5, V, 1], [3, 5, V, 7], [4, V, V, V]])
    assert f.key(a)[0] == f.key(a)[1] and f.key(a)[0] != f.key(a)[2]
    f.hear(a, torch.tensor([2, 2, 2]), torch.tensor([True, True, False]))
    sc = f.score(torch.tensor([2, 3]), a)
    assert torch.allclose(sc[0], torch.tensor([2.0, 2.0, 0.0]).log1p()) and (sc[1] == 0).all()
    w = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, reader='memory')
    from foraging.pick.world import World
    world = World(w, 'cpu', torch.Generator().manual_seed(0)); ag = Agent(world)
    ep = world.episode(16, torch.ones(16), torch.zeros(16), torch.zeros(16))
    tok = torch.randint(0, V, (16, w.max_len))
    p = Partner(ag.listener, 1e-3)
    assert torch.allclose(p(ep['lis_in'], tok)[0], ag.listener(ep['lis_in'], tok)[0])
    before = ag.listener(ep['lis_in'], tok)[0].detach().clone()
    p.learn(ep['lis_in'], tok, torch.zeros(16, dtype=torch.long))
    assert torch.allclose(ag.listener(ep['lis_in'], tok)[0], before)                 # the self is untouched


def test_e6b_runs(tmp_path):
    """E6B in training: partner models appear at adulthood, are calibrated against partners' picks, and are reset at birth."""
    c = make('E6B', 'no_adults', 0)
    assert (c.empathy, c.familiar_w, c.think_cost, c.think_top, c.adults, c.updates, c.think_audience) == (True, 0.25, 0.02, 16, 'none', 3000, '')
    with pytest.raises(ValueError): TrainCfg(think='think', think_top=0, empathy=True).validate()
    with pytest.raises(ValueError): TrainCfg(think='think', think_top=8, familiar_w=0.2, think_audience='mean').validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=22, turnover=4, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, reader='memory')
    cfg = TrainCfg(world=w2, **base, **T, adults='none', empathy=True, familiar_w=0.25, think_cost=0.02)
    out = run(tmp_path / 'E6B' / 'no_adults_s0', cfg, 'cpu', quiet=True)
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
    ev = [(e['update'], e['event'], e['slot']) for e in tr if 'event' in e]
    adult = cfg.nursery_len + cfg.school_len
    assert [e for e in ev if e[0] == adult] == [(adult, 'newborn', 0)] + [(adult, 'partner', i) for i in range(1, 5)]   # founders at adulthood; slot 0 was just reborn
    assert [e[0] for e in ev if e[1] == 'partner' and e[2] == 0] == [2 * adult]       # the newborn of update 9 gets one at its own adulthood
    assert any('cal_partner' in e and 'cal_self' in e and 'partner_loss' in e for e in tr)
    ck = torch.load(out / 'agents.pt', weights_only=False)
    assert len(ck['partners']) == 5


def test_e6c_typical_alone():
    """E6C scenes: a typical target without the contrast has no other object of its shape; with it, the noun alone is ambiguous."""
    w = World(WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, typical_alone=True), generator=torch.Generator().manual_seed(1))
    w.set_state(w.K.n_release, 'free')
    ep = w.episode(4000, 0.5, 0.3, 0.6, req=torch.full((4000,), REQ_KIND))
    T = ep['T']; typ = (T[:, 1:4] == w.proto[T[:, 0]]).all(1)
    same = (ep['objs'][:, :, 0] == T[:, 0:1]).sum(1) > 1
    has_c = (ep['roles'] == 1).any(1)
    assert typ.sum() > 200
    assert not (typ & ~has_c & same).any()                     # alone: no other object of the shape
    assert same[typ & has_c].all()                             # with the contrast: there is one
    assert 0.3 < (typ & has_c).float().sum() / typ.sum() < 0.7
    ep2 = w.episode(4000, 0.5, 0.3, 1.0, req=torch.full((4000,), REQ_KIND), all_foils=True, no_contrast=True)   # the battery's noun-alone scene
    T2 = ep2['T']; typ2 = (T2[:, 1:4] == w.proto[T2[:, 0]]).all(1)
    assert typ2.sum() > 200 and not ((ep2['objs'][:, :, 0] == T2[:, 0:1]).sum(1) > 1)[typ2].any()


def test_e6c_runs(tmp_path):
    """E6C in training: a model per other agent, re-copied when that slot gets a newborn; readouts by listener and scene."""
    c = make('E6C', 'no_adults', 0)
    assert (c.empathy, c.empathy_each, c.partner_from, c.world.typical_alone, c.familiar_w, c.updates) == (True, True, 'school', True, 0.25, 3000)
    with pytest.raises(ValueError): TrainCfg(partner_from='birth').validate()
    with pytest.raises(ValueError): TrainCfg(think='think', think_top=8, empathy_each=True, world=WorldCfg(reader='memory')).validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=22, turnover=4, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, reader='memory', typical_alone=True)
    cfg = TrainCfg(world=w2, **base, **T, adults='none', empathy=True, empathy_each=True, partner_from='school', familiar_w=0.25, think_cost=0.02)
    out = run(tmp_path / 'E6C' / 'no_adults_s0', cfg, 'cpu', quiet=True)
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
    assert any('cal_partner_young' in e for e in tr) and any('cal_partner_adult' in e for e in tr)
    assert any('len_alone' in e and 'len_contrast' in e and 'bare_young' in e and 'len_dep' in e for e in tr)
    ck = torch.load(out / 'agents.pt', weights_only=False)
    assert len(ck['partners']) == 5 and len(ck['familiar']) == 5
    P = [p for p in ck['partners'] if p is not None]
    assert P and all(len(p) == 4 for p in P)
    lang = [json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines()]
    assert any(r.get('mean', {}).get('typical_bare_think') is not None for r in lang)
    assert any(r.get('mean', {}).get('alone_bare_think') is not None for r in lang)
    ev = [(e['update'], e['slot']) for e in tr if e.get('event') == 'partner']
    assert ev[:5] == [(cfg.nursery_len, i) for i in range(5)]                         # models when speaking starts
    assert any('cal_partner_school' in e for e in tr)


def test_e7_clashes():
    """The clash count: one symbol meaning different shapes for different agents; names per shape."""
    from foraging.pick.measure import clashes
    objs = [[s, 0, 0, 0, 0] for s in (0, 1, 2) for _ in range(3)]
    code = [{0: 5, 1: 6, 2: 7}, {0: 5, 1: 7, 2: 8}, {0: 5, 1: 6, 2: 7}]              # agent 1 says 7 for shape 1, the others for shape 2
    said = [[[c[o[0]], 20] for o in objs] for c in code]
    lex = dict(typical=dict(objs=objs, said=[[[9] for _ in objs]] * 3, said_think=said))   # what is spoken: said_think where measured
    assert clashes(lex, [0, 1, 2]) == dict(shared=3, clash=1, names=round(5 / 3, 3), many=2)
    assert clashes(lex, [0, 2]) == dict(shared=3, clash=0, names=1.0, many=0)
    assert clashes(dict(typical=dict(objs=objs[:2], said=said)), [0, 1]) == dict(shared=0, clash=0, names=None, many=0)   # fewer than 3 uses: no word


def test_e7_runs(tmp_path):
    """E7 in training: an adult listener's network stops changing at adulthood while its store keeps changing; a newborn
    is not frozen until its own adulthood; clash counts and scene readouts are logged without empathy."""
    c = make('E7', 'limits', 0)
    assert c.updates == 3550 and (c.agents, c.turnover, c.critical_period, c.empathy, c.familiar_w, c.think_top, c.think_cost, c.world.typical_alone, c.world.reader) == \
        (10, 225, True, False, 0.0, 16, 0.02, True, 'memory')
    with pytest.raises(ValueError): TrainCfg(critical_period=True, world=WorldCfg(reader='memory_raw')).validate()
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=22, agents=6, turnover=3, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, reader='memory', typical_alone=True)
    cfg = TrainCfg(world=w2, **base, **T, adults='none', critical_period=True, think_cost=0.02)
    out = run(tmp_path / 'E7' / 'limits_s0', cfg, 'cpu', quiet=True)
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
    adult = cfg.nursery_len + cfg.school_len
    fz = {(e['update'], e['slot']): e for e in tr if e.get('event') == 'freeze'}
    born = [(e['update'], e['slot']) for e in tr if e.get('event') == 'newborn']
    assert sorted(k for k in fz if k[0] == adult) == [(adult, i) for i in range(1, 6)]   # slot 0 is reborn the update the founders become adults
    assert (2 * adult, 0) in fz                                                          # the newborn freezes at its own adulthood
    alive = [i for i in range(6) if all(s != i for _, s in born)]
    assert alive == [5]                                                                  # the founder never replaced
    ck = torch.load(out / 'agents.pt', weights_only=False)
    a = Agent(World(w2)); a.load_state_dict(ck['agents'][5])
    w_now = float(sum(p.detach().double().sum() for p in a.listener.parameters()))
    assert w_now == fz[(adult, 5)]['weights']                                            # not one weight changed after adulthood
    assert float(a.listener.a_cnt) != fz[(adult, 5)]['store']                            # but the store did
    nb = {(e['update'], e['slot']): e for e in tr if e.get('event') == 'newborn'}
    assert fz[(2 * adult, 0)]['weights'] != nb[(adult, 0)]['weights']                    # a child's network learns until its adulthood
    assert any('len_alone' in e and 'len_dep' in e and 'right_young' in e for e in tr)
    checks = [json.loads(l) for l in (out / 'checks.jsonl').read_text().splitlines()]
    assert all({'shared', 'clash', 'names', 'many'} <= set(r['community']['clash_all']) for r in checks)


def test_e8_grid_intent(tmp_path, monkeypatch):
    """E8: with grid_intent the forager is shown the listener's own choice (one-hot) and is paid for fetching it; the
    listener's loss is on its choice, masked to fetches that went as chosen; walking and the world reward are logged."""
    from foraging.pick import grid as G
    c = make('E8', 'grid12', 0)
    assert (c.grid, c.grid_intent, c.agents, c.turnover, c.updates, c.critical_period, c.adults) == (True, True, 12, 188, 3560, False, 'none')
    with pytest.raises(ValueError): TrainCfg(grid_intent=True).validate()
    seen = []
    orig = G.Grid.rollout
    def spy(self, foragers, owner, fit, tidx, wrong, radius, T=G.T_MAX, sample=True):
        seen.append((fit.clone(), tidx.clone()))
        return orig(self, foragers, owner, fit, tidx, wrong, radius, T=T, sample=sample)
    monkeypatch.setattr(G.Grid, 'rollout', spy)
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=1, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=14, agents=6, turnover=3, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=3, reader='memory', typical_alone=True)
    cfg = TrainCfg(world=w2, **base, **T, adults='none', think_cost=0.02, grid=True, grid_intent=True, grid_ramp=6, grid_T=12)
    out = run(tmp_path / 'E8' / 'grid12_s0', cfg, 'cpu', quiet=True)
    assert seen
    for fit, tidx in seen:                                             # the map shows one object, the chosen one, and pays for it
        assert ((fit == 0) | (fit == 1)).all() and (fit.sum(1) == 1).all() and (fit.argmax(1) == tidx).all()
    tr = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines() if '"event"' not in l]
    assert all('fetched' in e and 'chosen_right' in e and 'grid_none' in e for e in tr)
    assert all(0 <= e['fetched'] <= 1 and not e.get('skipped') for e in tr)
    assert any(e.get('event') == 'newborn' for e in map(json.loads, (out / 'train.jsonl').read_text().splitlines()))
    assert (out / 'done').exists()


def test_e9_free_parts(tmp_path):
    """E9 A: every part departs on its own; two- and three-part kinds are trained or never met; a kind map has a foil
    for every departing part; the battery has multi-part pools; a small run goes end to end.  The one-part world is
    untouched (three-part kinds stay invalid there)."""
    from foraging.pick.world import INVALID
    c = make('E9', 'A', 0); c.validate()
    assert (c.agents, c.turnover, c.updates, c.anchor_half_life, c.world.free_parts, c.world.shape_foils, c.world.n_vocab()) == (20, 113, 3560, 250, True, 2, 32)
    W = World(c.world, 'cpu', torch.Generator().manual_seed(3)); st, nd = W.K.status, W.K.ndep
    assert (st[nd == 3] != INVALID).all() and ((st == HELD) & (nd == 3)).any() and ((st == TRAIN) & (nd == 3)).any()
    assert (World(make('E7', 'no_critical', 0).world).K.status[nd == 3] == INVALID).all()
    with pytest.raises(ValueError): World(WorldCfg(free_parts=True, two_part=0.3))
    W.set_state(0, 'free')
    ep = W.episode(1500, 0.3, 0.0, 1.0, all_foils=True); T, objs = ep['T'], ep['objs']
    ndT = (T[:, 1:4] != W.proto[T[:, 0]]).sum(1)
    assert (ndT == 2).any() and (ndT == 3).any()
    for b in range(len(T)):
        t = T[b]
        assert int(((objs[b, :, :4] == t[:4]).all(-1)).sum()) == 1                      # one copy of the target
        for q in range(NPART):
            if t[1 + q] == W.proto[t[0], q]: continue
            diff = (objs[b, :, :4] != t[:4]).sum(1)
            assert ((diff == 1) & (objs[b, :, 1 + q] != t[1 + q])).any()               # a foil for every departing part
    from foraging.pick.measure import Battery
    assert {'train2', 'held2', 'train3', 'held3'} <= set(Battery(c.world, 0, 'cpu', 32).pools(0, 'free'))
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=14, agents=6, turnover=3, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T_ = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=2, reader='memory', typical_alone=True, free_parts=True, vocab=32)
    out = run(tmp_path / 'E9' / 'A_s0', TrainCfg(world=w2, **base, **T_, adults='none', think_cost=0.02, anchor_half_life=250), 'cpu', quiet=True)
    lang = [json.loads(l) for l in (out / 'language.jsonl').read_text().splitlines()]
    assert {'train2', 'held2', 'train3', 'held3'} <= set(lang[-1]['lexicon']) and 'said_think' in lang[-1]['lexicon']['held3']
    assert (out / 'done').exists()


def test_e9_b_eight_values(tmp_path):
    """E9 B: 8 values per part, in a process started with ALKOG_PICK_NV=8 (the constant is read at import).  The world,
    the foils for every departing part, the battery's pools and a small run; and a process with 5 values refuses B."""
    import os, subprocess, sys, textwrap
    code = textwrap.dedent(f"""
        import json, torch
        from foraging.pick.world import World, WorldCfg, NV, NPART, HELD, TRAIN
        from foraging.pick.experiments import make
        from foraging.pick.measure import Battery
        from foraging.pick.train import TrainCfg, run
        c = make('E9', 'B', 0); W = World(c.world, 'cpu', torch.Generator().manual_seed(3)); st, nd = W.K.status, W.K.ndep
        W.set_state(0, 'free'); ep = W.episode(600, 0.3, 0.0, 1.0, all_foils=True); T, objs = ep['T'], ep['objs']
        bad = 0
        for b in range(len(T)):
            t = T[b]
            for q in range(NPART):
                if t[1 + q] == W.proto[t[0], q]: continue
                diff = (objs[b, :, :4] != t[:4]).sum(1)
                bad += int(not ((diff == 1) & (objs[b, :, 1 + q] != t[1 + q])).any())
        pools = sorted(Battery(c.world, 0, 'cpu', 32).pools(0, 'free'))
        torch.set_num_threads(2)
        base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                    new_noun_at=8, naming_len=2, noun_cycle=6, noun_model_len=2, updates=10, agents=6, turnover=3, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
        T_ = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
        w2 = WorldCfg(n_shapes=14, late_nouns=2, sees_map=True, odd1=0.6, shape_foils=2, reader='memory', typical_alone=True, free_parts=True, values=8, vocab=40)
        out = run(r'{tmp_path}/E9/B_s0', TrainCfg(world=w2, **base, **T_, adults='none', think_cost=0.02, anchor_half_life=250), 'cpu', quiet=True)
        print(json.dumps(dict(NV=NV, NK=W.K.NK, vocab=c.world.n_vocab(), held1=int(((st == HELD) & (nd == 1)).sum()), three=int(((st == TRAIN) & (nd == 3)).sum()),
                              bad=bad, pools=pools, done=(out / 'done').exists(), proto_max=int(W.proto.max()))))
    """)
    env = dict(os.environ, ALKOG_PICK_NV='8', CUDA_VISIBLE_DEVICES='', PYTHONPATH='.')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d['NV'] == 8 and d['NK'] == 14 * 8 ** 3 and d['vocab'] == 40 and d['held1'] == 24 and d['three'] > 0
    assert d['bad'] == 0 and {'train2', 'held2', 'train3', 'held3'} <= set(d['pools']) and d['done'] and d['proto_max'] == 7


def test_e10_arapaho(tmp_path):
    """E10: Arapaho nouns with number marking.  Objects are one or more than one; the count foil is the other number;
    the adults say the stem, plus the noun's own plural ending for more than one, and that picks out the target; the
    wug nouns are never more than one while the world's plural is closed; a small run goes end to end and plural.py
    reads it."""
    from foraging.pick.arapaho import NOUNS, PLURAL_OF, WUG, N_NOUNS
    from foraging.pick import plural
    c = make('E10', 'arapaho', 0)
    assert (c.adults, c.world.grammar, c.world.n_shapes, c.world.plural, c.world.dev, c.world.n_vocab(), c.agents, c.turnover) == ('grammar', 'arapaho', 12, True, 0.0, 20, 10, 225)
    W = World(c.world, 'cpu', torch.Generator().manual_seed(1)); A = Adults(W)
    ep = W.episode(1200, 0.0, 0.0, 1.0, all_foils=True); T, objs = ep['T'], ep['objs']
    assert set(T[:, 4].tolist()) == {0, 1, 2}
    other = (objs[:, :, :4] == T[:, None, :4]).all(-1) & ((objs[:, :, 4] > 0) != (T[:, None, 4] > 0))
    same = (objs[:, :, :4] == T[:, None, :4]).all(-1) & ((objs[:, :, 4] > 0) == (T[:, None, 4] > 0))
    assert other.any(1).all() and (same.sum(1) == 1).all()                          # the other number is there; the target once
    m = A.messages(ep)
    for b in range(200):
        words = [t for t in m[b].tolist() if t != A.STOP]; s, n = int(T[b, 0]), int(T[b, 4])
        assert words == ([s] if n == 0 else [s, N_NOUNS + PLURAL_OF[s]])
    assert (A.interpret(m, ep) == ep['tidx']).all()
    W.plural_open = False
    ep = W.episode(2000, 0.0, 0.0, 1.0, all_foils=True)
    assert not (torch.isin(ep['objs'][:, :, 0], torch.tensor(WUG)) & (ep['objs'][:, :, 4] > 0)).any()
    with pytest.raises(ValueError): World(WorldCfg(n_shapes=12, grammar='arapaho', number=0.5, plural=True, dev=0.3))
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                updates=16, agents=6, turnover=3, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T_ = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    w2 = WorldCfg(**{k: v for k, v in vars(c.world).items()})
    out = run(tmp_path / 'E10' / 'arapaho_s0', TrainCfg(world=w2, **base, **T_, adults='grammar', think_cost=0.02), 'cpu', quiet=True)
    rows = [json.loads(l) for l in (out / 'language.jsonl').read_text().splitlines()]
    assert 'said_think' in rows[-1]['lexicon']['typical_many'] and rows[-1]['lexicon']['typical_many']['ref'][0][1] == N_NOUNS + PLURAL_OF[0]
    r = plural.check(rows[-1], nursery=6)
    assert 0 <= r['marked'] <= 1 and set(r['wug']) == set(WUG) and (out / 'done').exists()


def test_e11_english(tmp_path):
    """E11: English nouns.  The adults say the stem for one; for more than one: stem + -s / -es, the irregular plural word
    alone (men), or the stem again (sheep, which then picks out the least marked object: the one); a small run goes end
    to end and plural.py reads it."""
    from foraging.pick import english as EN, plural
    c = make('E11', 'english', 0)
    assert (c.world.grammar, c.world.n_shapes, c.world.n_vocab(), c.world.held_plural) == ('english', 12, 23, EN.WUG)
    assert EN.PLURAL_FORMS[0] == (0, 18) and EN.PLURAL_FORMS[3] == (3, 19) and EN.PLURAL_FORMS[5] == (12,) and EN.PLURAL_FORMS[10] == (10,)
    names = EN.symbol_names(23); assert [names[t] for t in EN.PLURAL_FORMS[6]] == ['children'] and names[18] == '-s'
    W = World(c.world, 'cpu', torch.Generator().manual_seed(1)); A = Adults(W)
    ep = W.episode(1200, 0.0, 0.0, 1.0, all_foils=True); T = ep['T']
    m = A.messages(ep); got = A.interpret(m, ep)
    for b in range(300):
        words = [t for t in m[b].tolist() if t != A.STOP]; s, n = int(T[b, 0]), int(T[b, 4])
        assert tuple(words) == ((s,) if n == 0 else EN.PLURAL_FORMS[s])
        if not (s == 10 and n > 0): assert got[b] == ep['tidx'][b]           # all but "sheep" for more than one
    sheep_many = (T[:, 0] == 10) & (T[:, 4] > 0)
    assert sheep_many.any() and (got[sheep_many] != ep['tidx'][sheep_many]).all()  # read as one sheep
    torch.set_num_threads(2)
    base = dict(B=240, proto_only=2, ramp=3, nursery_extra=1, school_len=3, handover=2, check_every=2, eval_n=40, log=2, think_k=4, think_refresh=2,
                updates=16, agents=6, turnover=3, bottleneck=0.5, recall_half_life=20, recall_keep=0.05)
    T_ = dict(think='think', habit=1.0, think_open=True, think_beta=0.0, think_len=3, think_share=1.0, think_chunk=50, anchor=0.1, anchor_keep=0.2, think_top=8)
    out = run(tmp_path / 'E11' / 'english_s0', TrainCfg(world=WorldCfg(**vars(c.world)), **base, **T_, adults='grammar', think_cost=0.02), 'cpu', quiet=True)
    rows = [json.loads(l) for l in (out / 'language.jsonl').read_text().splitlines()]
    plural.use('english'); r = plural.check(rows[-1], nursery=6)
    assert 0 <= r['marked'] <= 1 and set(r['wug']) == set(EN.WUG) and (out / 'done').exists()
    plural.use('arapaho')
