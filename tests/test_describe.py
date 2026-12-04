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
