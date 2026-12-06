import pytest
import json
"""Rule checks for the describe world (foraging/describe/README.md)."""
import torch
from foraging.describe.env import (World, frequencies, parts, kind, NK, NP, NV, IS_HELD, IS_HEAD, HEAD_KINDS, HELD_KINDS,
                                   TRAIN_KINDS, CLOSED_KINDS, KEEPER_VEC, FEAT, PICK)
from foraging.describe.agents import Keeper, Forager, STOP
from foraging.objects.train import play, replay_forager, M


def test_frequencies_head_tail_and_closed():
    f = frequencies()
    assert abs(float(f.sum()) - 1) < 1e-5 and float(f[IS_HELD].sum()) == 0
    assert abs(float(f[HEAD_KINDS].sum()) - 0.5) < 1e-5
    tail = f[TRAIN_KINDS[~IS_HEAD[TRAIN_KINDS]]]
    assert len(tail) == NK - 60 - 8 and float(tail.max() - tail.min()) < 1e-7
    c = frequencies('closed')
    assert int((c > 0).sum()) == 56 and float(c[CLOSED_KINDS[0]]) > float(c[CLOSED_KINDS[-1]]) and float(c[IS_HELD].sum()) == 0


def test_held_out_cover_every_value():
    P = parts(HELD_KINDS)
    assert len(HELD_KINDS) == 60 and all(len(set(P[:, i].tolist())) == NV for i in range(NP))
    assert kind(*parts(torch.tensor(317)).tolist()) == 317


def test_maps_need_exactly_the_chosen_parts():
    for n in (2, 3, 5, 8):
        w = World(2048, generator=torch.Generator().manual_seed(n)).reset(n_obj=n, radius=6)
        P, T = parts(w.kinds), parts(w.target)
        assert ((w.kinds[:, 1:] != w.target[:, None]).all())
        assert (((P[:, 1:] != T[:, None]) & w.need[:, None]).any(-1)).all()            # naming the needed parts is enough
        for i in range(NP):                                                               # and each needed part is needed
            only_i = ((P[:, 1:] != T[:, None]).sum(-1) == 1) & (P[:, 1:, i] != T[:, None, i])
            assert (only_i.any(1) | ~w.need[:, i]).all()
        assert int(IS_HELD[w.kinds].sum()) == 0
        assert int(w.need.sum(1).max()) <= n - 1


def test_held_out_maps_and_forced_requests():
    w = World(512, generator=torch.Generator().manual_seed(0)).reset('only')
    assert IS_HELD[w.target].all() and not IS_HELD[w.kinds[:, 1:]].any()
    need = torch.zeros(4, NP, dtype=torch.bool); need[:, 2] = True
    t = TRAIN_KINDS[:4]
    w = World(4, generator=torch.Generator().manual_seed(0)).reset(target=t, need=need)
    assert torch.equal(w.target, t) and torch.equal(w.need, need)


def test_keeper_sees_the_set_and_blind_keeper_does_not():
    w = World(64, generator=torch.Generator().manual_seed(0)).reset(n_obj=5)
    x = w.target_features(); assert x.shape == (64, KEEPER_VEC)
    assert float(x[:, -7:].sum(1).max()) == 4                                            # four other objects present
    wb = World(64, generator=torch.Generator().manual_seed(0), blind=True).reset(n_obj=5)
    assert float(wb.target_features()[:, FEAT:].abs().sum()) == 0
    # the keeper's reading does not depend on the order of the other objects
    K = Keeper(); n = 7
    others = x[:, FEAT:FEAT + n * FEAT].view(64, n, FEAT); pres = x[:, FEAT + n * FEAT:]
    perm = torch.randperm(n)
    x2 = torch.cat((x[:, :FEAT], others[:, perm].flatten(1), pres[:, perm]), -1)
    assert torch.allclose(K.see(x), K.see(x2), atol=1e-5)


def test_right_and_wrong_pick():
    w = World(2, generator=torch.Generator().manual_seed(0)).reset(n_obj=2, radius=2)
    w.pos = w.obj_pos[:, 0].clone(); w.pos[1] = w.obj_pos[1, 1]
    r = w.step(torch.full((2,), PICK))
    assert abs(float(r[0]) - 0.99) < 1e-6 and abs(float(r[1]) + 0.51) < 1e-6
    assert w.done.all()


def test_replay_matches_play():
    torch.manual_seed(0)
    K, Fos = Keeper(), [Forager() for _ in range(M)]
    cfg = dict(silent=False, blind=False, mode='open', symbol_cost=0.02)
    w = World(16, T=6, generator=torch.Generator().manual_seed(1)).reset(n_obj=3, radius=3)
    d = play(w, K, Fos, cfg)
    ix = torch.arange(4)
    of = replay_forager(Fos[0], d, ix)
    assert torch.allclose(of['lp_act'], d['lp_act'][:, ix], atol=1e-5)


class PartByPart(torch.nn.Module):
    """A scripted keeper with a perfect language: two symbols per part (part, 4 + value), all parts, in order."""
    def see(self, x): return x
    def mouth(self, h, forced=None, greedy=False):
        P = h[:, :FEAT].view(-1, NP, NV).argmax(-1)
        tok = torch.full((len(h), 8), STOP, dtype=torch.long)
        for i in range(NP): tok[:, 2 * i] = i; tok[:, 2 * i + 1] = 4 + P[:, i]
        z = torch.zeros(len(h)); return tok, z, z, torch.full((len(h),), 8.0)
    def value(self, h): return torch.zeros(len(h), 1)


def test_measures_find_a_part_by_part_language():
    from foraging.describe import analysis as A
    A.DEV = 'cpu'
    conf = dict(mode='open', blind=False, silent=False, symbol_cost=0.0)
    K = PartByPart()
    words, _ = A.part_words(K, conf, per_value=12)
    assert all(x['ok'] for x in words.values()) and words[(2, 3)]['word'] == (2, 7)
    comb = A.combination(K, conf, words, per_pair=8)
    assert comb['both_words'] == 1.0 and comb['order_consistency'] == 1.0
    assert A.part_order(words, comb) == [0, 1, 2, 3]
    assert A.structure(K, conf, n_tail=40)['topsim'] > 0.8
    c = A.context(K, conf, words, n=20)
    assert c['holds_needed_word'] == 1.0 and c['changes_with_need'] == 0.0             # it always says everything


def test_oracle_names_exactly_the_needed_parts():
    w = World(256, generator=torch.Generator().manual_seed(3)).reset(n_obj=8, radius=6)
    tok = w.oracle_tokens(); P = parts(w.target)
    for b in range(256):
        said = {int(tok[b, 2 * j]): int(tok[b, 2 * j + 1]) - 4 for j in range(NP) if int(tok[b, 2 * j]) != STOP}
        assert set(said) == {i for i in range(NP) if w.need[b, i]}
        assert all(said[i] == int(P[b, i]) for i in said)


def test_tail_gate_and_oracle_train_one_update(tmp_path):
    from foraging.describe.train import run
    for kw in (dict(tail_gate=True), dict(oracle=True)):
        out = run(tmp_path / str(len(kw)) / next(iter(kw)), updates=2, B=64, device='cpu', log=1, **kw)
        assert (out / 'checkpoint.pt').exists()


def test_resume_starts_from_saved_weights(tmp_path):
    import json
    from foraging.describe.train import run
    first = run(tmp_path / 'a', category=True, updates=2, B=64, device='cpu', log=1)
    saved = torch.load(first / 'checkpoint.pt')['keeper']
    from foraging.describe.agents import Keeper
    K = Keeper(); K.load_state_dict(saved)
    second = run(tmp_path / 'b', category=True, resume=first / 'checkpoint.pt', updates=0, B=64, device='cpu', log=1)
    after = torch.load(second / 'checkpoint.pt')['keeper']
    assert all(torch.equal(saved[k], after[k]) for k in saved)          # no updates: the weights are the saved ones
    assert json.loads((second / 'config.json').read_text())['resumed_from']['updates_before'] == 2


def test_nursery_world_one_part_no_head():
    w = World(512, generator=torch.Generator().manual_seed(4), p_need=(1, 0, 0, 0), head_share=0.0).reset(n_obj=8, radius=6)
    assert (w.need.sum(1) == 1).all() and not IS_HEAD[w.target].any()


class Holistic(torch.nn.Module):
    """A scripted keeper with an arbitrary name per kind: no part can be read from the message."""
    def __init__(self):
        super().__init__(); self.names = torch.randint(0, 16, (NK, 8), generator=torch.Generator().manual_seed(5))
    def see(self, x): return x
    def mouth(self, h, forced=None, greedy=False):
        k = (h[:, :FEAT].view(-1, NP, NV).argmax(-1) * torch.tensor([125, 25, 5, 1])).sum(1)
        z = torch.zeros(len(h)); return self.names[k], z, z, torch.full((len(h),), 8.0)
    def value(self, h): return torch.zeros(len(h), 1)


def test_probe_reads_parts_only_from_a_part_language():
    from foraging.describe import analysis as A
    A.DEV = 'cpu'
    conf = dict(mode='open', blind=False, silent=False, symbol_cost=0.0)
    good = A.probe(PartByPart(), conf, n_train=300, n_test=100, per_held=2)
    assert good['one']['mean_held_out'] > 0.95 and good['all']['mean_held_out'] > 0.95
    bad = A.probe(Holistic(), conf, n_train=300, n_test=100, per_held=2)
    assert bad['one']['mean_held_out'] < 0.4 and bad['all']['mean_held_out'] < 0.4
    oracle = A.probe(None, dict(conf, oracle=True), n_train=300, n_test=100, per_held=2)
    assert oracle['one']['mean_held_out'] > 0.95


def test_count_code_finds_additive_counts():
    from foraging.describe import analysis as A
    A.DEV = 'cpu'
    conf = dict(mode='open', blind=False, silent=False, symbol_cost=0.0)
    assert A.count_code(PartByPart(), conf, n_train=400, n_test=200)['best_r2_held_out'] > 0.95   # count of 4 + v = parts with value v
    assert A.count_code(Holistic(), conf, n_train=400, n_test=200)['best_r2_held_out'] < 0.2


def test_category_request_shows_only_the_needed_parts():
    w = World(256, generator=torch.Generator().manual_seed(6), category=True).reset(n_obj=8, radius=6)
    x = w.target_features(); req = x[:, :FEAT].view(-1, NP, NV)
    assert torch.equal(req.sum(-1).bool(), w.need)                                    # one value for each needed part, nothing else
    assert torch.equal(req.argmax(-1)[w.need], parts(w.target)[w.need])
    assert float(x[:, FEAT:].abs().sum()) == 0                                          # no map
    P, T = parts(w.kinds), parts(w.target)
    match = ((P == T[:, None]) | ~w.need[:, None]).all(-1)                              # objects that fit the request
    assert (match.sum(1) == 1).all() and match[:, 0].all()                              # exactly one: the target


def test_confusion_maps_test_lumped_values_and_keep_the_rules():
    from foraging.describe.env import confusion_from, parts, NV, IS_HELD
    # a keeper that says the same for colour red (10) and colour white (14), and for shape ring (3)
    ms = [(i,) for i in range(20)]; ms[14] = ms[10]; ms[3] = ms[10]
    C = confusion_from(ms)
    assert C[10, 14] and C[14, 3] and not C[10, 10] and C.sum() == 6
    need = torch.zeros(2000, 4, dtype=torch.bool); need[:, 2] = True
    red = torch.tensor([k for k in range(625) if int(parts(torch.tensor(k))[2]) == 0 and not IS_HELD[k]])
    target = red[torch.randint(len(red), (2000,), generator=torch.Generator().manual_seed(1))]
    w = World(2000, generator=torch.Generator().manual_seed(2), category=True, confuse=1.0, confusion=C)
    w.reset(n_obj=8, radius=6, target=target, need=need)
    P = parts(w.kinds)
    assert (P[:, 1, 2] == 4).float().mean() > 0.75                      # white, unless that kind is held out
    assert (P[:, 2:, 0] == 3).float().mean() > 0.3                       # other objects are often rings
    fits = (P[:, :, 2] == 0)                                             # red: only the target
    assert fits[:, 0].all() and not fits[:, 1:].any()
    assert not IS_HELD[w.kinds].any()


def test_confuse_trains_one_update(tmp_path):
    from foraging.describe.train import run
    out = run(tmp_path / 'c', category=True, confuse=0.5, updates=2, B=64, device='cpu', log=1)
    assert 'distinct' in json.loads((out / 'curve.json').read_text())[0]


# ------------------------------------------------------------------------------------------- prototype world
def test_prototype_tables():
    from foraging.describe.prototype import PROTO, OWNER, HELD_DEP, HELD_KINDS, ALL_DEPARTURES
    for q in range(1, 4): assert sorted(PROTO[:, q].tolist()) == list(range(5))        # each value is one shape's
    assert len(HELD_KINDS) == 15 and len(ALL_DEPARTURES) == 60
    for q in range(1, 4):
        assert (HELD_DEP[:, q].sum(0) == 1).all() and (HELD_DEP[:, q].sum(1) == 1).all()   # one per value, one per shape
        for v in range(5): assert not HELD_DEP[OWNER[q, v], q, v]


def test_prototype_maps():
    from foraging.describe.prototype import ProtoWorld, PROTO, HELD_KINDS
    w = ProtoWorld(4000, dev=0.0, generator=torch.Generator().manual_seed(3)).reset(n_obj=8, radius=6)
    P = parts(w.kinds)
    assert (P == PROTO[P[..., 0]]).all()                                               # absorb phase: prototypes only
    assert ((w.kinds[:, 1:] == w.target[:, None]).sum(1) == 0).all()                    # the target's kind is unique
    w = ProtoWorld(4000, dev=0.3, contrast=1.0, generator=torch.Generator().manual_seed(4)).reset(n_obj=8, radius=6)
    P = parts(w.kinds)
    assert ((w.kinds[:, 1:] == w.target[:, None]).sum(1) == 0).all()
    assert (P[:, 1, 0] == P[:, 0, 0]).all() and ((P[:, 1] != P[:, 0]).sum(1) == 1).all()   # contrast: one part apart
    typical = (P[:, 0] == PROTO[P[:, 0, 0]]).all(1)
    assert 0.6 < typical.float().mean() < 0.8
    assert not torch.isin(w.kinds, HELD_KINDS).any()
    w = ProtoWorld(500, dev=0.3, generator=torch.Generator().manual_seed(5)).reset('only', n_obj=8, radius=6)
    assert torch.isin(w.target, HELD_KINDS).all()


class Marked(torch.nn.Module):
    """A scripted keeper: the shape (0-4), then, only for a departure, the part (5-7) and the value (8-12)."""
    def __init__(self, always=False): super().__init__(); self.always = always
    def see(self, x): return x
    def mouth(self, h, forced=None, greedy=False):
        from foraging.describe.prototype import PROTO
        from foraging.watchtower.agents import STOP
        p = h[:, :FEAT].view(-1, NP, NV).argmax(-1); tok = torch.full((len(h), 8), STOP)
        tok[:, 0] = p[:, 0]; j = torch.ones(len(h), dtype=torch.long)
        for q in range(1, NP):
            say = (p[:, q] != PROTO[p[:, 0], q]) | self.always
            for sym in (4 + q, 8 + p[:, q]):
                tok[torch.arange(len(h)), j] = torch.where(say, torch.as_tensor(sym).expand(len(h)), tok[torch.arange(len(h)), j])
                j = j + say.long()
        z = torch.zeros(len(h)); return tok, z, z, (tok != STOP).sum(1).float()
    def value(self, h): return torch.zeros(len(h), 1)


def test_markedness_measures_on_scripted_keepers():
    from foraging.describe import analysis as A, markedness as M
    A.DEV = 'cpu'
    good = M.lexicon(Marked())
    assert good['n_nouns'] == 5 and good['n_value_words'] == 15 and good['departure_differs'] == 1.0
    assert good['markedness']['word_said_when_departing'] == 1.0 and good['markedness']['word_said_when_typical'] == 0.0
    assert good['held_out_both_words'] == 1.0
    wordy = M.lexicon(Marked(always=True))
    assert wordy['markedness']['word_said_when_typical'] == 1.0


def test_prototype_trains_one_update(tmp_path):
    from foraging.describe.train import run
    for p in ('absorb', 'mixed'):
        out = run(tmp_path / p, proto=p, updates=2, B=64, device='cpu', log=1)
        assert (out / 'checkpoint.pt').exists()


def test_prototype_foils():
    """With odd=1, a departing target has a shape foil (another shape, same departure) in slot 2 and a part
    foil (same shape, another part departing) in slot 3; typical targets get none; no held-out kinds."""
    from foraging.describe.prototype import ProtoWorld, PROTO, HELD_KINDS
    w = ProtoWorld(4000, dev=0.3, contrast=1.0, odd=1.0, generator=torch.Generator().manual_seed(6)).reset(n_obj=8, radius=6)
    P = parts(w.kinds); T = P[:, 0]
    dep = ~(T == PROTO[T[:, 0]]).all(1)
    assert not torch.isin(w.kinds, HELD_KINDS).any()
    assert ((w.kinds[:, 1:] == w.target[:, None]).sum(1) == 0).all()
    S, Q = P[dep, 2], P[dep, 3]; Td = T[dep]
    q = (Td != PROTO[Td[:, 0]]).long().argmax(1); r = torch.arange(len(Td))
    assert (S[:, 0] != Td[:, 0]).all()                                                   # shape foil: another shape ...
    assert (S[r, q] == Td[r, q]).all()                                                   # ... with the target's departing value
    assert ((S != PROTO[S[:, 0]]).sum(1) == 1).all()                                     # ... and departing only there
    assert (Q[:, 0] == Td[:, 0]).all()                                                   # part foil: same shape ...
    qf = (Q != PROTO[Q[:, 0]]).long().argmax(1)
    assert ((Q != PROTO[Q[:, 0]]).sum(1) == 1).all() and (qf != q).all()                 # ... departing in another part
    assert not ((P[dep, 4, 0] == Td[:, 0]) & ((P[dep, 4] != PROTO[Td[:, 0]]).long().argmax(1) == q)).all()  # no value foil by default
    wv = ProtoWorld(4000, dev=0.3, contrast=1.0, odd=1.0, value_foil=True, generator=torch.Generator().manual_seed(6)).reset(n_obj=8, radius=6)
    Pv = parts(wv.kinds); Tv = Pv[:, 0]; dv = ~(Tv == PROTO[Tv[:, 0]]).all(1)
    V, Tvd = Pv[dv, 4], Tv[dv]; qv = (Tvd != PROTO[Tvd[:, 0]]).long().argmax(1); rv = torch.arange(len(Tvd))
    assert (V[:, 0] == Tvd[:, 0]).all()                                                  # value foil: same shape ...
    assert ((V != PROTO[V[:, 0]]).sum(1) == 1).all() and ((V != PROTO[V[:, 0]]).long().argmax(1) == qv).all()   # ... same part
    assert (V[rv, qv] != Tvd[rv, qv]).all() and not torch.isin(wv.kinds, HELD_KINDS).any()                   # ... another value
    w0 = ProtoWorld(4000, dev=0.0, odd=1.0, generator=torch.Generator().manual_seed(7)).reset(n_obj=8, radius=6)
    P0 = parts(w0.kinds); assert (P0 == PROTO[P0[..., 0]]).all()                         # absorb phase: still prototypes only


class Strange(torch.nn.Module):
    """A scripted keeper with a name per typical kind (0-4) and one word (15) for every departure."""
    def see(self, x): return x
    def mouth(self, h, forced=None, greedy=False):
        from foraging.describe.prototype import PROTO
        from foraging.watchtower.agents import STOP
        p = h[:, :FEAT].view(-1, NP, NV).argmax(-1); tok = torch.full((len(h), 8), STOP)
        typ = (p == PROTO[p[:, 0]]).all(1)
        tok[:, 0] = torch.where(typ, p[:, 0], torch.full_like(p[:, 0], 15))
        z = torch.zeros(len(h)); return tok, z, z, (tok != STOP).sum(1).float()
    def value(self, h): return torch.zeros(len(h), 1)


def test_departure_marker_found_on_strange_keeper():
    from foraging.describe import analysis as A, markedness as M
    A.DEV = 'cpu'
    L = M.lexicon(Strange())
    assert L['departure_marker']['word'] == '15' and L['departure_marker']['present'] == 1.0 and L['departure_marker']['others'] == 0.0
    assert L['distinct_departures'] == 1 and L['n_value_words'] == 0
    good = M.lexicon(Marked())
    assert good['distinct_departures'] == 60


def test_foils_train_one_update(tmp_path):
    from foraging.describe.train import run
    out = run(tmp_path / 'odd', proto='mixed', odd=0.7, updates=2, B=64, device='cpu', log=1)
    assert json.loads((out / 'config.json').read_text())['odd'] == 0.7


def test_prototype_oracle_tokens_and_one_update(tmp_path):
    from foraging.describe.prototype import ProtoWorld, PROTO
    from foraging.watchtower.agents import STOP
    w = ProtoWorld(2000, dev=0.3, odd=0.7, generator=torch.Generator().manual_seed(8)).reset(n_obj=8, radius=6)
    tok = w.oracle_tokens(); T = parts(w.target)
    dep = ~(T == PROTO[T[:, 0]]).all(1)
    assert (tok[:, 0] == T[:, 0]).all()
    assert (tok[~dep, 1] == STOP).all() and (tok[dep, 1] >= 5).all() and (tok[dep, 1] <= 7).all()
    q = tok[dep, 1] - 4
    assert (tok[dep, 2] - 8 == T[dep][torch.arange(int(dep.sum())), q]).all()
    from foraging.describe.train import run
    out = run(tmp_path / 'oracle', proto='absorb', odd=0.7, oracle=True, updates=2, B=64, device='cpu', log=1)
    assert (out / 'checkpoint.pt').exists()


def test_retry_world_keeps_looking_after_a_wrong_pick():
    from foraging.describe.prototype import ProtoWorld
    from foraging.objects.env import PICK, STAY
    for retry in (False, True):
        w = ProtoWorld(4, dev=0.3, wrong_cost=0.1, timeout_cost=0.5, retry=retry,
                       generator=torch.Generator().manual_seed(9)).reset(n_obj=3, radius=2)
        w.pos = w.obj_pos[:, 1].clone()                                       # stand on a wrong object
        r = w.step(torch.full((4,), PICK))
        assert torch.allclose(r, torch.full((4,), -0.1 - 0.01))
        assert bool(w.done.all()) is (not retry)
        if retry:
            assert w.gone[:, 1].all() and not w.gone[:, [0, 2]].any()
            assert w.render()[torch.arange(4), 2, w.obj_pos[:, 1, 0] + w.o, w.obj_pos[:, 1, 1] + w.o].sum() == 0
            r = w.step(torch.full((4,), PICK))                                 # the removed object cannot be picked again
            assert torch.allclose(r, torch.full((4,), -0.01)) and not w.done.any()
            w.pos = w.obj_pos[:, 0].clone(); r = w.step(torch.full((4,), PICK))
            assert torch.allclose(r, torch.full((4,), 1 - 0.01)) and w.done.all()
            assert (w.stats['right'] == 1).all() and (w.stats['wrong'] == 1).all() and (w.stats['timeout'] == 0).all()
    w = ProtoWorld(4, timeout_cost=0.5, retry=True, generator=torch.Generator().manual_seed(9)).reset(n_obj=3, radius=2)
    for _ in range(w.T): r = w.step(torch.full((4,), STAY))
    assert torch.allclose(r, torch.full((4,), -0.01 - 0.5)) and (w.stats['timeout'] == 1).all()


def test_school_schedule_trains(tmp_path):
    from foraging.describe.train import run
    sch = dict(nursery_extra=0, length=2, wrong=0.5, timeout=0.5, odd=0.9, explore=3.0)
    out = run(tmp_path / 'school', proto='mixed', odd=0.3, oracle=True, school=sch, updates=11, B=32, device='cpu', log=1, stage_max=0.0)
    curve = json.loads((out / 'curve.json').read_text())
    assert curve[0]['wrong_cost'] == 0.0 and curve[0]['explore'] == 3.0                   # the nursery
    assert curve[-1]['wrong_cost'] == 0.5 and curve[-1]['odd'] == 0.9 and curve[-1]['explore'] == 1.0


@pytest.mark.parametrize('kind,first_cost,first_retry', [('free', 0.0, False), ('retry', 0.5, True)])
def test_nursery_split(tmp_path, kind, first_cost, first_retry):
    from foraging.describe.train import run
    sch = dict(nursery_extra=0, length=2, wrong=0.5, timeout=0.5, odd=0.9, explore=3.0, nursery=kind)
    out = run(tmp_path / kind, proto='mixed', odd=0.3, oracle=True, school=sch, updates=11, B=32, device='cpu', log=1, stage_max=0.0)
    curve = json.loads((out / 'curve.json').read_text())
    assert curve[0]['wrong_cost'] == first_cost and curve[0]['retry'] == float(first_retry)   # the nursery gives only one of the two
    assert curve[-1]['wrong_cost'] == 0.5 and curve[-1]['retry'] == 1.0                 # school is the same for both


def test_community_adults_then_turns(tmp_path):
    from foraging.describe.train import run
    sch = dict(nursery_extra=0, length=2, wrong=0.5, timeout=0.5, odd=0.9, explore=3.0)
    out = run(tmp_path / 'com', proto='mixed', odd=0.3, school=sch, community=5, handover=2, updates=12, B=40, device='cpu', log=1, stage_max=0.0)
    curve = json.loads((out / 'curve.json').read_text())
    assert curve[0]['adult'] is True and curve[-1]['adult'] is False                     # adults first, then the agents
    assert {r['speaker'] for r in curve} == set(range(5))                                 # everyone takes a turn as keeper
    events = [e['event'] for e in json.loads((out / 'events.json').read_text())]
    assert 'adults leave' in events
    for i in range(5): assert (out / f'speaker_{i}' / 'checkpoint.pt').exists()
    K, Fos, conf = __import__('foraging.describe.analysis', fromlist=['load']).load(out / 'speaker_2')  # loads as an ordinary run
    assert len(Fos) == 4 and conf['speaker'] == 2


def test_agent_shares_word_embedding():
    from foraging.describe.agents import Agent
    a = Agent()
    assert a.f.ears.embedding is a.k.mouth.embedding


def test_school_fades_retry(tmp_path):
    from foraging.describe.train import run
    sch = dict(nursery_extra=0, length=2, wrong=0.5, timeout=0.5, odd=0.9, explore=3.0, fade_retry=True)
    out = run(tmp_path / 'fade', proto='mixed', odd=0.3, oracle=True, school=sch, updates=11, B=32, device='cpu', log=1, stage_max=0.0)
    curve = json.loads((out / 'curve.json').read_text())
    assert curve[0]['retry'] == 1.0 and curve[-1]['retry'] == 0.0                         # one wrong pick ends the episode after school


def test_retry_share_is_per_episode():
    from foraging.describe.prototype import ProtoWorld
    w = ProtoWorld(4000, dev=0.3, retry=0.25, generator=torch.Generator().manual_seed(1)).reset(n_obj=8, radius=6)
    assert abs(float(w.retry_on.float().mean()) - 0.25) < 0.03
