"""The bigger prototype world (10 shapes, 21 symbols).  World size is fixed at import (DESCRIBE_SHAPES,
ALKOG_VOCAB), so each check runs in its own Python process."""
import json, os, subprocess, sys, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_py(code, shapes=10, vocab=21, check=True):
    env = dict(os.environ, DESCRIBE_SHAPES=str(shapes), ALKOG_VOCAB=str(vocab), PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
    if check: assert r.returncode == 0, r.stderr[-3000:]
    return r


def test_world_structure():
    run_py("""
        import torch, collections
        from foraging.describe import prototype as P, env as E
        from foraging.watchtower.agents import VOCAB, STOP
        assert (E.N_SHAPE, E.NK, E.FEAT, E.NCH, VOCAB, STOP) == (10, 1250, 25, 28, 21, 21)
        assert (P.PROTO[:5] == torch.tensor([[0, 4, 3, 0], [1, 2, 1, 1], [2, 0, 2, 2], [3, 3, 0, 4], [4, 1, 4, 3]])).all()   # the original five
        assert (P.OWNS.sum(0)[1:] == 2).all()                                    # each value typical for two shapes
        sh = (P.PROTO[:, None, 1:] == P.PROTO[None, :, 1:]).sum(-1); sh.fill_diagonal_(0)
        assert int(sh.max()) <= 1
        assert len(P.TYPICAL_KINDS) == 10 and len(P.ALL_DEPARTURES) == 120 and len(P.HELD_KINDS) == 15
        assert int(P.HELD_DEP.sum((1, 2)).max()) <= 2 and not (P.HELD_DEP & P.OWNS).any()
        c = collections.Counter()
        for k in P.ALL_DEPARTURES[~torch.isin(P.ALL_DEPARTURES, P.HELD_KINDS)]:
            p = E.parts(k); s = int(p[0]); q = [i for i in range(1, 4) if p[i] != P.PROTO[s, i]][0]; c[(q, int(p[q]))] += 1
        assert set(c.values()) == {7} and len(c) == 15
        w = P.ProtoWorld(2048, dev=0.3, contrast=0.5, odd=1.0, value_foil=True, device='cpu', generator=torch.Generator().manual_seed(1)).reset('exclude')
        assert not w.is_held[w.kinds].any() and not (w.kinds[:, 1:] == w.kinds[:, :1]).any()
        tok = w.oracle_tokens(); T = E.parts(w.target); dep = ~(T == w.proto[T[:, 0]]).all(1)
        q = (T != w.proto[T[:, 0]]).long().argmax(1)
        ok = (tok[:, 0] == T[:, 0]) & torch.where(dep, (tok[:, 1] == 9 + q) & (tok[:, 2] == 13 + T[torch.arange(2048), q]), tok[:, 1] == STOP)
        assert ok.all() and int(tok[tok != STOP].max()) <= 17
        F = E.parts(w.kinds[:, 2]); qq = q.clamp(min=1); vv = T[torch.arange(2048), qq]
        foil = dep & (F[torch.arange(2048), qq] == vv) & (F[:, 0] != T[:, 0])
        assert foil[dep].all() and not P.OWNS[F[:, 0], qq, vv][foil].any()       # shape foils, never from a shape that owns the value
        assert w.render().shape[1] == 28
    """)


def test_prototype_world_refuses_other_sizes():
    r = run_py("import foraging.describe.prototype", shapes=7, check=False)
    assert r.returncode != 0 and 'multiple of 5' in r.stderr


def test_community_run_and_analyses(tmp_path):
    out = tmp_path / 'big'
    run_py(f"""
        from foraging.describe.train import run
        run(r'{out}', proto='absorb', odd=0.3, value_foil=True, school=dict(nursery_extra=2, length=4, wrong=0.5, timeout=0.5, odd=0.9,
            explore=3.0, nursery='both', fade_retry=True), community=5, handover=2, updates=8, B=64, vocab=21, stage_max=1.0,
            device='cpu', log=2, heldout_every=4)
    """)
    conf = json.loads((out / 'config.json').read_text())
    assert conf['shapes'] == 10 and conf['symbols'] == 21 and conf['vocab'] == 21
    rows = [json.loads(l) for l in (out / 'curve.json').read_text().splitlines()][0]
    assert any('heldout' in r for r in rows)
    run_py(f"""
        from foraging.describe import markedness as M, heldout as H
        M.N = 256; H.N = 256
        r = M.analyse(r'{out / 'speaker_0'}')
        assert len(r['language']['nouns']) == 10
        h = H.analyse(r'{out / 'speaker_0'}')
        assert h['speaking']['summary']['held_out']['n'] == 15 and h['speaking']['summary']['trained']['n'] == 105
    """)
    r = run_py(f"from foraging.describe import analysis as A; A.load(r'{out / 'speaker_0'}')", shapes=5, vocab=16, check=False)
    assert r.returncode != 0 and 'DESCRIBE_SHAPES=10' in r.stderr
