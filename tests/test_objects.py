"""Checks for the objects world and trainer."""
import torch
from foraging.objects.env import (World, IS_HELD, HELD_OUT, NEIGHBOURS, PICK, parts, frequencies, kind, SIZE, VIEW,
                                  R_RIGHT, R_WRONG, R_TICK)
from foraging.objects.train import play, replay_forager, speak, blocks, M
from foraging.objects.agents import Keeper, Forager


def make(B=256, seed=0, **kw):
    return World(B, generator=torch.Generator().manual_seed(seed), **{k: v for k, v in kw.items() if k == 'zipf'}) \
        .reset(kw.get('held_out', 'exclude'))


def test_frequencies():
    f = frequencies(1.0)
    assert torch.isclose(f.sum(), torch.tensor(1.0)) and (f[IS_HELD] == 0).all()
    s = f.sort(descending=True).values
    assert 0.2 < s[0] < 0.25 and 0.45 < s[:5].sum() < 0.55
    u = frequencies(0.0)
    assert torch.allclose(u[~IS_HELD], u[~IS_HELD][0])


def test_held_out_balanced_and_never_in_training():
    for i in range(3):
        counts = torch.bincount(torch.tensor([h[i] for h in HELD_OUT]), minlength=4)
        assert (counts == 2).all()
    w = make(4096)
    assert not IS_HELD[w.kinds].any()
    w = make(1024, held_out='only')
    assert IS_HELD[w.target].all() and not IS_HELD[w.kinds[:, 1:]].any()


def test_one_right_object_and_two_lookalikes():
    w = make(2048)
    assert ((w.kinds[:, 1:] == w.target[:, None]).sum(1) == 0).all()
    diff = (parts(w.kinds[:, 1:3]) != parts(w.target)[:, None]).sum(-1)
    assert (diff == 1).all() and (w.kinds[:, 1] != w.kinds[:, 2]).all()
    assert all(len(set(map(tuple, w.obj_pos[b].tolist()))) == 8 for b in range(100))
    assert ((NEIGHBOURS[:, :, None] == NEIGHBOURS[:, None, :]).sum((1, 2)) == 9).all()


def test_rewards_for_right_and_wrong_pick():
    w = make(2)
    w.obj_pos[:, 0] = torch.tensor([7, 9]); w.obj_pos[:, 1] = torch.tensor([7, 5])
    w.pos[:] = torch.tensor([[7, 9], [7, 5]])
    r = w.step(torch.tensor([PICK, PICK]))
    assert torch.allclose(r, torch.tensor([R_RIGHT + R_TICK, R_WRONG + R_TICK])) and w.done.all()
    assert w.stats['right'].tolist() == [1, 0] and w.stats['wrong'].tolist() == [0, 1]


def test_view_shows_object_parts():
    w = make(1)
    w.obj_pos[0, 0] = torch.tensor([6, 5]); w.pos[0] = torch.tensor([7, 7])          # up 1, left 2 of the forager
    v = w.view()[0]
    p = parts(w.target[0])
    assert v[2, 1, 0] == 1 and v[3 + p[0], 1, 0] == 1 and v[7 + p[1], 1, 0] == 1 and v[11 + p[2], 1, 0] == 1
    w.pos[0] = torch.tensor([1, 1]); v = w.view()[0]
    assert v[0, 0].all() and v[0, :, 0].all() and not v[0, 2, 2]                       # wall around a corner


def test_replay_matches_play():
    torch.manual_seed(0)
    K, Fos = Keeper(), [Forager() for _ in range(M)]
    w = make(32, seed=3)
    d = play(w, K, Fos, dict(silent=False, symbol_cost=0.02, zipf=1.0))
    _, lp, _, _, _ = speak(K, d['target_vec'], forced=d['tok'])
    assert torch.allclose(lp, d['lpK'], atol=1e-4)
    for m, s in enumerate(blocks(32)):
        ix = torch.arange(s.start, s.stop)
        o = replay_forager(Fos[m], d, ix); a = d['alive'][:, ix]
        assert torch.allclose(o['lp_act'][a], d['lp_act'][:, ix][a], atol=1e-4)
    assert torch.allclose(d['r'][0], -0.02 * d['lenK'] + R_TICK + R_RIGHT * (d['r'][0] > 0.5) + R_WRONG * (d['r'][0] < -0.4), atol=1e-5)


def test_curriculum_world_and_gates():
    from foraging.objects.train import Gates, STAGES
    w = World(512, generator=torch.Generator().manual_seed(2)).reset(n_obj=2, radius=2)
    assert w.kinds.shape == (512, 2) and ((w.obj_pos - SIZE // 2).abs().max(-1).values <= 2).all()
    assert ((parts(w.kinds[:, 1]) != parts(w.target)).sum(-1) == 1).all()
    g = Gates(0.02, stage_max=50, ramp=100)
    assert g.world() == (2, 2) and g.cost(0) == 0
    for u in range(9): assert g.after_update(u, 0.7) is None                 # window not full yet
    e = g.after_update(9, 0.7); assert e['reason'] == 'mastered' and g.world() == STAGES[1]
    for u in range(10, 59): assert g.after_update(u, 0.0) is None
    e = g.after_update(59, 0.0); assert e['reason'] == 'time limit' and g.world() == STAGES[2]
    assert g.check_cost(60, 0.5) is None                                        # not at the full world yet
    g.stage = len(STAGES) - 1
    assert g.check_cost(70, 0.05) is None and g.check_cost(80, 0.2)['update'] == 81
    assert g.cost(81) == 0 and abs(g.cost(131) - 0.01) < 1e-9 and g.cost(500) == 0.02
    assert Gates(0.0, 50, 100).check_cost(0, 1.0) is None and Gates(0.02, 50, 100, curriculum=False).last_stage()


def test_partial_requests():
    w = World(2048, generator=torch.Generator().manual_seed(4), p_parts=(0.4, 0.3, 0.3)).reset()
    n = w.spec.sum(1)
    assert set(n.tolist()) == {1, 2, 3} and abs(float((n == 1).float().mean()) - 0.4) < 0.05
    m = w.matches(w.kinds)
    assert m[:, 0].all() and not m[:, 1:3].any()                    # look-alikes differ in a named part
    f = w.target_features()
    assert f.shape == (2048, 15) and (f[:, 12:].sum(1) == n).all() and (f[:, :12].sum(1) == n).all()
    held = World(256, generator=torch.Generator().manual_seed(5), p_parts=(1, 0, 0)).reset('only')
    assert held.spec.all()                                           # held-out tests name every part
    # picking any object with the named part is right
    w = World(1, generator=torch.Generator().manual_seed(6), p_parts=(1, 0, 0)).reset()
    i = int(w.spec[0].nonzero()); other = 0 if i else 1
    k = parts(w.target)[0].clone(); k[other] = (k[other] + 1) % 4
    w.kinds[0, 5] = kind(*k.tolist())
    w.pos[0] = w.obj_pos[0, 5]
    assert w.step(torch.tensor([PICK]))[0] > 0.5


def test_new_keeper_imitates_old():
    from foraging.objects.train import imitate, requests, speak
    torch.manual_seed(0); g = torch.Generator().manual_seed(7)
    cfg = dict(zipf=1.0, p_parts=[0.0, 0.0, 1.0], freq_mode='kinds')
    old = Keeper()
    new, learned, same = imitate(old, cfg, 200, 3e-3, 'cpu', g, bottleneck=16)
    assert learned > 0.8 and 0 <= same <= 1
    assert requests(cfg, 8, 'cpu', g).shape == (8, 15)


def test_small_channel():
    from foraging.objects.train import speak
    from foraging.objects.agents import STOP
    torch.manual_seed(0)
    x = torch.rand(256, 15)
    tok = speak(Keeper(vocab=4, max_len=3), x)[0]
    said = tok[:, :3]
    assert ((said < 4) | (said == STOP)).all() and (tok[:, 3:] == STOP).all()
    from foraging.watchtower.agents import Mouth          # the full channel is the watchtower decoder exactly
    K = Keeper(); m = Mouth(128); m.load_state_dict(K.mouth.state_dict())
    torch.manual_seed(2); full = K.mouth(K.see(x))[0]
    torch.manual_seed(2); plain = m(K.see(x))[0]
    assert torch.equal(full, plain)
