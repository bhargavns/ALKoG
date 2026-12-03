"""Tests for the objects study (pass lines in README.md).

    python -m foraging.objects.analysis --summarise results/objects
"""
from pathlib import Path
import argparse, json
import numpy as np
import torch
from foraging.errand.words import padded, disentanglement
from foraging.metrics import spearman, edit
from .env import World, NK, IS_HELD, TRAIN_KINDS, PARTS, frequencies, parts, request_features, name
from .agents import Keeper, Forager, STOP, VOCAB, MAX_LEN
from .train import play, speak, blocks

N = 4096
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def load(run):
    cp = torch.load(Path(run) / 'checkpoint.pt', map_location=DEV, weights_only=False)
    conf = cp['config']
    K = Keeper(vocab=conf.get('vocab', 16), max_len=conf.get('max_len', 8)).to(DEV); K.load_state_dict(cp['keeper']); K.eval()
    Fos = []
    for sd in cp['foragers']:
        f = Forager().to(DEV); f.load_state_dict(sd); f.eval(); Fos.append(f)
    return K, Fos, cp['config']


@torch.no_grad()
def returns(K, Fos, conf, controls=(), held_out='exclude', seed=0):
    torch.manual_seed(seed)
    w = World(N, conf['zipf'], device=DEV, generator=torch.Generator(device=DEV).manual_seed(seed),
              p_parts=conf.get('p_parts', (0, 0, 1)), freq_mode=conf.get('freq_mode', 'kinds')).reset(held_out)
    d = play(w, K, Fos, conf, controls=controls)
    ret = d['r'].sum(0)
    out = dict(ret=float(ret.mean()), **{k: float(v.mean()) for k, v in d['stats'].items()}, length=float(d['lenK'].mean()))
    named = w.spec.sum(1)
    out['right_by_parts_named'] = {int(n): round(float(d['stats']['right'][named == n].mean()), 3)
                                   for n in (1, 2, 3) if (named == n).any()}
    out['ret_by_forager'] = [round(float(ret[s].mean()), 3) for s in blocks(N)]
    return out


def strip(tokens):
    return [tuple(row[:row.index(STOP)] if STOP in row else row) for row in tokens.tolist()]


@torch.no_grad()
def lexicon(K, spec=(True, True, True)):
    """The keeper's greedy message for every kind, naming the parts in `spec`."""
    k = torch.arange(NK, device=DEV)
    sp = torch.tensor(spec, device=DEV).expand(NK, 3)
    return strip(speak(K, request_features(k, sp), greedy=True)[0])


def part_words(K):
    """Greedy message for each single-part request ("anything red"): {(part index, value): message}."""
    out = {}
    for i in range(3):
        spec = tuple(j == i for j in range(3)); msgs = lexicon(K, spec); P = parts(torch.arange(NK)).numpy()
        for v in range(4): out[(i, v)] = msgs[int(np.nonzero(P[:, i] == v)[0][0])]
    return out


def reuse(full, words, kinds):
    """Mean share of the symbols of each part's single-part word that appear in the kind's full message."""
    P = parts(torch.arange(NK)).numpy(); scores = []
    for k in kinds:
        for i in range(3):
            w = set(words[(i, int(P[k, i]))])
            if w: scores.append(len(w & set(full[k])) / len(w))
    return float(np.mean(scores)) if scores else 0.0


def features(msgs):
    """Bag-of-symbol counts and position one-hots."""
    P = padded(msgs)
    bag = np.stack([(P == s).sum(1) for s in range(VOCAB)], 1)
    pos = np.concatenate([np.eye(VOCAB + 1)[P[:, i]] for i in range(P.shape[1])], 1)
    return np.concatenate([bag, pos], 1).astype(np.float32)


def fit_predict(X, y, Xq, steps=300, wd=1e-2):
    """Multinomial logistic regression; predictions for Xq."""
    lin = torch.nn.Linear(X.shape[1], 4); opt = torch.optim.Adam(lin.parameters(), 0.05, weight_decay=wd)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(lin(Xt), yt); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return lin(torch.tensor(Xq)).argmax(1).numpy()


def decomposability(msgs, P, train):
    """Per kind: share of its 3 parts read correctly by decoders trained on the other training kinds' messages."""
    X = features(msgs); out = np.zeros(NK)
    for k in range(NK):
        others = [j for j in train if j != k]
        out[k] = np.mean([fit_predict(X[others], P[others, i], X[k:k + 1])[0] == P[k, i] for i in range(3)])
    return out


def language(K, zipf, freq_mode='kinds'):
    msgs = lexicon(K); P = parts(torch.arange(NK)).numpy()
    train = TRAIN_KINDS.tolist(); held = [k for k in range(NK) if IS_HELD[k]]
    freq = frequencies(zipf, freq_mode).numpy()
    pairs = [(i, j) for i in range(NK) for j in range(i + 1, NK)]
    topsim = spearman([int((P[i] != P[j]).sum()) for i, j in pairs], [edit(msgs[i], msgs[j]) for i, j in pairs])
    F = {n: P[:, i] for i, n in enumerate(('shape', 'top', 'colour'))}
    Pm = padded(msgs)
    bosdis = disentanglement([(Pm == s).sum(1) for s in range(VOCAB)], F)
    posdis = disentanglement([Pm[:, i] for i in range(Pm.shape[1])], F)
    dec = decomposability(msgs, P, train)
    shuffled = [msgs[i] for i in np.random.default_rng(0).permutation(NK)]      # same messages, kinds scrambled
    chance = float(decomposability(shuffled, P, train)[train].mean())
    length = np.array([len(m) for m in msgs])
    ft = freq[train]
    res = dict(topsim=topsim, posdis=posdis, bosdis=bosdis, distinct=len(set(msgs)),
               distinct_train=len(set(msgs[k] for k in train)), mean_length=float(length[train].mean()),
               decomposability_train=float(dec[train].mean()), decomposability_held=float(dec[held].mean()), decomposability_chance=chance,
               freq_vs_length=spearman(ft, length[train]) if zipf else None,
               freq_vs_decomposability=spearman(ft, dec[train]) if zipf else None)
    words = part_words(K); scrambled = [msgs[i] for i in np.random.default_rng(1).permutation(NK)]
    res.update(part_words={f'{PARTS[i][v]}': ' '.join(map(str, m)) or '(silence)' for (i, v), m in words.items()},
               distinct_part_words=len({m for m in words.values() if m}),
               part_word_reuse=reuse(msgs, words, train), part_word_reuse_chance=reuse(scrambled, words, train),
               part_word_reuse_held=reuse(msgs, words, held))
    res['lexicon'] = [dict(kind=name(k), held_out=bool(IS_HELD[k]), frequency=round(float(freq[k]), 4),
                           says=' '.join(map(str, msgs[k])) or '(silence)', decomposability=round(float(dec[k]), 3))
                      for k in sorted(range(NK), key=lambda k: -freq[k])]
    return res


def analyse(run, silent_run=None):
    run = Path(run); K, Fos, conf = load(run)
    res = dict(config=conf, returns={})
    for nm, controls in (('normal', ()), ('blocked', ('block',)), ('shuffled', ('shuffle',))):
        res['returns'][nm] = returns(K, Fos, conf, controls)
    res['returns']['held_out'] = returns(K, Fos, conf, held_out='only')
    if silent_run:
        sK, sF, sconf = load(silent_run)
        sconf = dict(sconf, zipf=conf['zipf'])                       # the silent foragers, on this run's maps
        res['returns']['silent_control'] = returns(sK, sF, sconf)
        res['returns']['silent_held_out'] = returns(sK, sF, sconf, held_out='only')
    if not conf['silent']: res['language'] = language(K, conf['zipf'], conf.get('freq_mode', 'kinds'))
    (run / 'analysis.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def verdict(r):
    R = r['returns']; L = r.get('language'); v = {}
    if 'silent_control' in R:
        gain = R['normal']['ret'] - R['silent_control']['ret']
        lost = min(R['normal']['ret'] - R['blocked']['ret'], R['normal']['ret'] - R['shuffled']['ret'])
        v['1_useful'] = gain >= 0.3 and lost >= 0.5 * gain
        v['2_held_out'] = R['held_out']['ret'] - R['silent_held_out']['ret'] >= 0.3
    if L:
        v['3_structure'] = (L['topsim'] or 0) >= 0.4 and max(L['posdis'], L['bosdis']) >= 0.2
        if L['freq_vs_length'] is not None:
            fl, fd = L['freq_vs_length'], L['freq_vs_decomposability']
            v['4_frequency'] = fl == fl and fd == fd and fl <= -0.3 and fd <= -0.3       # nan fails
    return v


def summarise(root):
    root = Path(root); out = {}
    for run in sorted(p for p in root.iterdir() if p.is_dir() and (p / 'checkpoint.pt').exists() and not p.name.startswith('silent')):
        seed = run.name.rsplit('_', 1)[1]; silent = root / f'silent_{seed}'
        r = analyse(run, silent if (silent / 'checkpoint.pt').exists() else None)
        v = verdict(r); R, L = r['returns'], r['language']
        out[run.name] = dict(verdict=v, returns=R, language={k: x for k, x in L.items() if k != 'lexicon'}, lexicon=L['lexicon'])
        f = lambda x: 'n/a' if x is None or x != x else f'{x:+.2f}'
        print(f"{run.name:12s} ret {R['normal']['ret']:+.2f} (right {R['normal']['right']:.2f}) blk {R['blocked']['ret']:+.2f} "
              f"shuf {R['shuffled']['ret']:+.2f} silent {R.get('silent_control', {}).get('ret', float('nan')):+.2f} | "
              f"held-out {R['held_out']['ret']:+.2f} (right {R['held_out']['right']:.2f}) vs "
              f"{R.get('silent_held_out', {}).get('ret', float('nan')):+.2f} | topsim {L['topsim']:.2f} posdis {L['posdis']:.2f} "
              f"bosdis {L['bosdis']:.2f} len {L['mean_length']:.1f} words {L['distinct_train']}/56 | decomp train "
              f"{L['decomposability_train']:.2f} held {L['decomposability_held']:.2f} chance {L['decomposability_chance']:.2f} | freq~len {f(L['freq_vs_length'])} "
              f"freq~decomp {f(L['freq_vs_decomposability'])} | part words {L['distinct_part_words']}/12 reuse "
              f"{L['part_word_reuse']:.2f} (chance {L['part_word_reuse_chance']:.2f}, held {L['part_word_reuse_held']:.2f}) | "
              f"right by parts named {R['normal']['right_by_parts_named']} | " + ' '.join(f"{k}={'PASS' if x else 'fail'}" for k, x in v.items()),
              flush=True)
    (root / 'summary.json').write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--summarise'); p.add_argument('--run'); p.add_argument('--silent-run')
    a = p.parse_args()
    if a.summarise: summarise(a.summarise)
    else:
        r = analyse(a.run, a.silent_run); print(json.dumps(r['returns'], indent=1)); print(verdict(r))
