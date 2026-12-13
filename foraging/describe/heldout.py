"""Where does composition fail on departures never seen in training: in speaking or in listening?

    python -m foraging.describe.heldout --run results/describe_proto/community_fade_0

For a community run, each speaker_<i> folder holds agent i as keeper and the other four as foragers.

* Listening: the same foragers, on maps whose target is a training departure or a held-out departure, hear
  (a) the learned keeper, (b) the scripted adults' description (shape, part, value), (c) nothing (blocked).
  If (b) is high on held-out targets, the foragers can read a description of a kind they never met.
  Plain maps (as in training) and foil maps (shape, part and value foils all present).
* Speaking: the keeper's greedy message for every departure, scored against the adults' grammar: the noun
  (first symbol), whether a departure is marked at all, the part word, the value word, and the whole message.
"""
from pathlib import Path
import argparse, json
import torch
from foraging.objects.train import play
from . import analysis as A
from .env import NP, NV, N_SHAPE
from .markedness import message_of, TRAIN_DEPARTURES
from .prototype import ProtoWorld, PROTO, HELD_DEP, HELD_KINDS, ALL_DEPARTURES, departure, describe_kind

N = 4096


def world(conf, seed, odd, value_foil):
    return ProtoWorld(N, dev=conf['dev'], contrast=conf['contrast'], odd=odd, value_foil=value_foil, device=A.DEV,
                      generator=torch.Generator(device=A.DEV).manual_seed(seed))


@torch.no_grad()
def listening(K, Fos, conf, seed=0):
    out = {}
    for pool_name, pool in (('trained', TRAIN_DEPARTURES), ('held_out', HELD_KINDS)):
        for maps, odd, vf in (('plain', conf.get('odd', 0.0), False), ('foils', 1.0, True)):
            for who, cfg_extra, controls in (('learned', {}, ()), ('scripted', dict(oracle=True), ()), ('blocked', {}, ('block',))):
                for sample in (True, False):
                    torch.manual_seed(seed)
                    g = torch.Generator().manual_seed(seed)
                    targets = pool[torch.randint(len(pool), (N,), generator=g)]
                    w = world(conf, seed, odd, vf).reset('exclude', target=targets)
                    r = play(w, K, Fos, dict(conf, symbol_cost=0.0, **cfg_extra), sample=sample, controls=controls)['stats']['right']
                    out[f'{pool_name}/{maps}/{who}/{"sampled" if sample else "greedy"}'] = round(float(r.mean()), 3)
    return out


def speaking(K):
    deps = [(s, q, v) for s in range(N_SHAPE) for q in range(1, NP) for v in range(NV) if v != int(PROTO[s, q])]
    held = {tuple(x) for x in HELD_DEP.nonzero().tolist()}
    msgs = dict(zip(deps, message_of(K, [int(departure(*d)) for d in deps])))
    rows = []
    for (s, q, v), m in msgs.items():
        rows.append(dict(kind=describe_kind(int(departure(s, q, v))), held=(s, q, v) in held, message=' '.join(map(str, m)),
                         noun=len(m) > 0 and m[0] == s, marked=len(m) > 1, part=len(m) > 1 and m[1] == N_SHAPE - 1 + q,
                         value=len(m) > 2 and m[2] == N_SHAPE + 3 + v, exact=m == (s, N_SHAPE - 1 + q, N_SHAPE + 3 + v)))
    summ = {}
    for name, sel in (('trained', [r for r in rows if not r['held']]), ('held_out', [r for r in rows if r['held']])):
        summ[name] = {k: round(sum(r[k] for r in sel) / len(sel), 3) for k in ('noun', 'marked', 'part', 'value', 'exact')}
        summ[name]['n'] = len(sel)
    return dict(summary=summ, held_out=[{k: r[k] for k in ('kind', 'message')} for r in rows if r['held']])


def analyse(folder):
    K, Fos, conf = A.load(folder)
    res = dict(listening=listening(K, Fos, conf), speaking=speaking(K))
    (Path(folder) / 'heldout.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True); p.add_argument('--out', default=None)
    a = p.parse_args()
    folders = sorted(Path(a.run).glob('speaker_*')) or [Path(a.run)]
    allres = {}
    for f in folders:
        r = analyse(f); allres[f.name] = r
        L, S = r['listening'], r['speaking']['summary']
        print(f"{f.name}: listen (sampled) trained plain L/S/B {L['trained/plain/learned/sampled']:.2f}/{L['trained/plain/scripted/sampled']:.2f}/"
              f"{L['trained/plain/blocked/sampled']:.2f} | held-out plain {L['held_out/plain/learned/sampled']:.2f}/{L['held_out/plain/scripted/sampled']:.2f}/"
              f"{L['held_out/plain/blocked/sampled']:.2f} | held-out foils {L['held_out/foils/learned/sampled']:.2f}/{L['held_out/foils/scripted/sampled']:.2f}/"
              f"{L['held_out/foils/blocked/sampled']:.2f} || speak trained {S['trained']} held-out {S['held_out']}", flush=True)
    if a.out: Path(a.out).write_text(json.dumps(allres, indent=1))
