"""Measures and pass lines for the describe study (README.md).

    python -m foraging.describe.analysis --summarise results/describe
    python -m foraging.describe.analysis --run results/describe/describe_0 --silent-run results/describe/silent_0

All language measures use the keeper's greedy message on constructed maps (full world, 8 objects): the
target and which of its parts are needed are chosen by the test, the other objects as in training.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse, json
import numpy as np
import torch
from foraging.errand.words import padded, disentanglement
from foraging.metrics import spearman, edit
from foraging.objects.train import play, speak, blocks
from .env import World, P_NEED, NK, NP, NV, PARTS, PART_NAMES, IS_HELD, IS_HEAD, HEAD_KINDS, HELD_KINDS, TRAIN_KINDS, parts, name
from .agents import Keeper, Forager, STOP, VOCAB, MAX_LEN

N = 4096
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TAIL_KINDS = TRAIN_KINDS[~IS_HEAD[TRAIN_KINDS]]


def load(run):
    cp = torch.load(Path(run) / 'checkpoint.pt', map_location=DEV, weights_only=False)
    conf = cp['config']
    from .env import N_SHAPE
    want = (conf.get('shapes', 5), conf.get('symbols', 16))
    if want != (N_SHAPE, VOCAB):
        raise ValueError(f'{run} was trained with {want[0]} shapes and {want[1]} symbols; set DESCRIBE_SHAPES={want[0]} '
                         f'ALKOG_VOCAB={want[1]} (now {N_SHAPE} and {VOCAB})')
    K = Keeper(vocab=conf.get('vocab', 16), max_len=conf.get('max_len', 8)).to(DEV); K.load_state_dict(cp['keeper']); K.eval()
    Fos = []
    for sd in cp['foragers']:
        f = Forager().to(DEV); f.load_state_dict(sd); f.eval(); Fos.append(f)
    return K, Fos, cp['config']


def world(conf, n, seed):
    return World(n, conf['mode'], device=DEV, generator=torch.Generator(device=DEV).manual_seed(seed), blind=conf['blind'],
                 p_need=conf.get('p_need', P_NEED), head_share=conf.get('head_share', 0.5), category=conf.get('category', False))


def strip(tokens):
    return [tuple(row[:row.index(STOP)] if STOP in row else row) for row in tokens.tolist()]


class Scripted(torch.nn.Module):
    """A stand-in keeper that says given messages (for the synthesis test)."""
    def __init__(self, tokens):
        super().__init__(); self.tokens = tokens
    def see(self, x): return x
    def mouth(self, h, forced=None, greedy=False):
        z = torch.zeros(len(h), device=h.device)
        return self.tokens, z, z, (self.tokens != STOP).sum(1).float()
    def value(self, h): return torch.zeros(len(h), 1, device=h.device)


# ---------------------------------------------------------------------------------------------- behaviour
@torch.no_grad()
def returns(K, Fos, conf, controls=(), held_out='exclude', seed=0):
    torch.manual_seed(seed)
    w = world(conf, N, seed).reset(held_out)
    d = play(w, K, Fos, conf, controls=controls)
    ret, right = d['r'].sum(0), d['stats']['right']
    out = dict(ret=float(ret.mean()), **{k: float(v.mean()) for k, v in d['stats'].items()}, length=float(d['lenK'].mean()))
    k = w.need.sum(1)
    out['right_by_parts_needed'] = {int(n): round(float(right[k == n].mean()), 3) for n in range(1, NP + 1) if (k == n).any()}
    head = IS_HEAD.to(DEV)[w.target]
    if held_out == 'exclude':
        out['right_head'] = float(right[head].mean()); out['right_tail'] = float(right[~head].mean())
    return out


@torch.no_grad()
def messages(K, conf, target, need, seed=0):
    """Greedy messages for targets [n] with needed parts [n, 4] on otherwise ordinary full maps."""
    w = world(conf, len(target), seed).reset(target=target.to(DEV), need=need.to(DEV))
    if conf.get('oracle'): return strip(w.oracle_tokens())                                 # the scripted keeper
    return strip(speak(K, w.target_features(), greedy=True)[0])


def ngrams(m):
    """Symbols and adjacent pairs of symbols in a message."""
    return {(s,) for s in m} | {tuple(m[i:i + 2]) for i in range(len(m) - 1)}


def pick(kinds, n, rng):
    kinds = np.asarray(kinds); return kinds[rng.permutation(len(kinds))[:n]]


# ---------------------------------------------------------------------------------------------- language
def part_words(K, conf, per_value=40, seed=1):
    """For each part value: the tail kinds with that value, on maps where only that part is needed.  Its word is
    the symbol or symbol pair most present in those messages and least present in the messages for the part's
    other values.  Returns {(part, value): dict(word, present, others, ok)} and the messages."""
    rng = np.random.default_rng(seed); P = parts(TAIL_KINDS).numpy(); words, msgs = {}, {}
    for i in range(NP):
        need = torch.zeros(1, NP, dtype=torch.bool); need[0, i] = True
        for v in range(NV):
            ks = torch.tensor(pick(TAIL_KINDS.numpy()[P[:, i] == v], per_value, rng))
            msgs[(i, v)] = messages(K, conf, ks, need.expand(len(ks), -1), seed + 10 * i + v)
        for v in range(NV):
            mine = msgs[(i, v)]; cands = Counter(g for m in mine for g in ngrams(m))
            best = None
            for g in cands:
                present = np.mean([g in ngrams(m) for m in mine])
                others = max(np.mean([g in ngrams(m) for m in msgs[(i, u)]]) for u in range(NV) if u != v)
                if best is None or present - others > best['present'] - best['others']:
                    best = dict(word=g, present=float(present), others=float(others))
            if best is None: best = dict(word=(), present=0.0, others=0.0)
            best['ok'] = best['present'] >= 0.7 and best['others'] <= 0.3
            words[(i, v)] = best
    return words, msgs


def contains(m, g):
    return len(g) > 0 and any(tuple(m[j:j + len(g)]) == g for j in range(len(m) - len(g) + 1))


def first(m, g):
    return next(j for j in range(len(m) - len(g) + 1) if tuple(m[j:j + len(g)]) == g)


def combination(K, conf, words, per_pair=60, seed=2):
    """Maps where two parts are needed: does the message hold both parts' words, and in a consistent order?"""
    rng = np.random.default_rng(seed); both, order, covered = [], [], 0; by_pair = {}
    for i, j in combinations(range(NP), 2):
        ks = torch.tensor(pick(TAIL_KINDS.numpy(), per_pair, rng))
        need = torch.zeros(len(ks), NP, dtype=torch.bool); need[:, i] = need[:, j] = True
        P = parts(ks).numpy(); ms = messages(K, conf, ks, need, seed + 7 * i + j); hits, before = [], []
        for m, p in zip(ms, P):
            wi, wj = words[(i, p[i])], words[(j, p[j])]
            if not (wi['ok'] and wj['ok']): continue
            covered += 1
            h = contains(m, wi['word']) and contains(m, wj['word']); hits.append(h)
            if h: before.append(first(m, wi['word']) < first(m, wj['word']))
        both += hits
        if before: order.append(max(np.mean(before), 1 - np.mean(before)))
        by_pair[f'{PART_NAMES[i]}+{PART_NAMES[j]}'] = dict(both=float(np.mean(hits)) if hits else None,
                                                           first=None if not before else float(np.mean(before)))
    return dict(both_words=float(np.mean(both)) if both else 0.0, order_consistency=float(np.mean(order)) if order else None,
                covered=covered / (per_pair * 6), by_pair=by_pair)


def part_order(words, comb):
    """Order of the parts in synthesised messages: by how often each part's word came first in two-part maps."""
    score = np.zeros(NP)
    for key, v in comb['by_pair'].items():
        if v['first'] is None: continue
        a, b = (PART_NAMES.index(x) for x in key.split('+'))
        score[a] += v['first']; score[b] += 1 - v['first']
    return list(np.argsort(-score, kind='stable'))


def context(K, conf, words, n=100, seed=3):
    """Tail kinds on four maps, each needing a different single part: does the message change with what is
    needed, and does it hold the needed part's word?"""
    rng = np.random.default_rng(seed); ks = torch.tensor(pick(TAIL_KINDS.numpy(), n, rng)); P = parts(ks).numpy()
    per = []
    for i in range(NP):
        need = torch.zeros(n, NP, dtype=torch.bool); need[:, i] = True
        per.append(messages(K, conf, ks, need, seed + i))
    changes = np.mean([len({per[i][k] for i in range(NP)}) > 1 for k in range(n)])
    holds = np.mean([contains(per[i][k], words[(i, P[k, i])]['word']) for i in range(NP) for k in range(n)
                     if words[(i, P[k, i])]['ok']] or [0.0])
    return dict(changes_with_need=float(changes), holds_needed_word=float(holds))


def head_and_tail(K, conf, contexts=20, seed=4):
    """Head kinds: the same message whatever is needed?  Lengths of head and tail messages on training-like maps."""
    stab, lex = [], {}
    for h in HEAD_KINDS.tolist():
        w = world(conf, contexts, seed + h).reset(target=torch.full((contexts,), h, device=DEV))
        ms = strip(speak(K, w.target_features(), greedy=True)[0]); top, c = Counter(ms).most_common(1)[0]
        stab.append(c / contexts); lex[name(h)] = ' '.join(map(str, top)) or '(silence)'
    w = world(conf, N, seed).reset()
    ms = strip(speak(K, w.target_features(), greedy=True)[0]); L = np.array([len(m) for m in ms])
    head = IS_HEAD.to(DEV)[w.target].cpu().numpy()
    return dict(head_stability=float(np.mean(stab)), head_length=float(np.median(L[head])),
                tail_length=float(np.median(L[~head])), head_mean_length=float(L[head].mean()),
                tail_mean_length=float(L[~head].mean()), head_messages=lex)


@torch.no_grad()
def synthesis(K, Fos, conf, words, order, seed=5):
    """Held-out targets on full maps: messages built from the learned part words, in the learned order, for the
    needed parts.  Right picks where every needed word exists, against the same maps with silence."""
    w = world(conf, N, seed).reset('only'); P = parts(w.target).cpu().numpy(); need = w.need.cpu().numpy()
    tok = torch.full((N, MAX_LEN), STOP, dtype=torch.long); ok = np.zeros(N, dtype=bool)
    for b in range(N):
        ws = [words[(i, P[b, i])] for i in order if need[b, i]]
        if not all(x['ok'] for x in ws): continue
        m = [s for x in ws for s in x['word']][:MAX_LEN]; tok[b, :len(m)] = torch.tensor(m); ok[b] = True
    res = dict(covered=float(ok.mean()))
    if not ok.any(): return dict(res, right=None, right_blocked=None)
    out = []
    for controls in ((), ('block',)):
        w2 = world(conf, N, seed).reset('only')
        d = play(w2, Scripted(tok.to(DEV)), Fos, dict(conf, silent=False), controls=controls)
        out.append(float(d['stats']['right'].cpu().numpy()[ok].mean()))
    return dict(res, right=out[0], right_blocked=out[1])


def structure(K, conf, n_tail=300, seed=6):
    """Topographic similarity and disentanglement over full descriptions (all four parts needed)."""
    rng = np.random.default_rng(seed)
    ks = torch.tensor(np.concatenate((HEAD_KINDS.numpy(), pick(TAIL_KINDS.numpy(), n_tail, rng))))
    ms = messages(K, conf, ks, torch.ones(len(ks), NP, dtype=torch.bool), seed); P = parts(ks).numpy()
    pairs = [(a, b) for a in range(len(ks)) for b in range(a + 1, len(ks))]
    topsim = spearman([int((P[a] != P[b]).sum()) for a, b in pairs], [edit(ms[a], ms[b]) for a, b in pairs])
    F = {nm: P[:, i] for i, nm in enumerate(PART_NAMES)}; Pm = padded(ms)
    return dict(topsim=topsim, posdis=disentanglement([Pm[:, i] for i in range(Pm.shape[1])], F),
                bosdis=disentanglement([(Pm == s).sum(1) for s in range(VOCAB)], F), distinct=len(set(ms)) / len(ms))


def language(K, Fos, conf):
    words, _ = part_words(K, conf)
    comb = combination(K, conf, words); order = part_order(words, comb)
    res = dict(part_words={f'{PART_NAMES[i]} {PARTS[i][v]}': dict(word=' '.join(map(str, x['word'])), present=round(x['present'], 2),
                                                                   others=round(x['others'], 2), ok=x['ok'])
                           for (i, v), x in words.items()},
               n_part_words=int(sum(x['ok'] for x in words.values())), combination=comb,
               part_order=[PART_NAMES[i] for i in order])
    res.update(context(K, conf, words)); res.update(head_and_tail(K, conf)); res.update(structure(K, conf))
    res['synthesis'] = synthesis(K, Fos, conf, words, order)
    return res


# ---------------------------------------------------------------------------------------------- probe
def message_features(ms):
    """Symbol counts, the symbol at each position (STOP once the message has ended) and the length: enough for a
    linear read-out to find a code in single symbols, in positions or in how often a symbol repeats."""
    X = torch.zeros(len(ms), VOCAB + MAX_LEN * (VOCAB + 1) + 1)
    for r, m in enumerate(ms):
        for s in m: X[r, s] += 1
        for j in range(MAX_LEN): X[r, VOCAB + j * (VOCAB + 1) + (m[j] if j < len(m) else STOP)] = 1
        X[r, -1] = len(m)
    return X


def linear_probe(Xtr, ytr, Xte_list, steps=600, decay=1e-3, seed=0):
    """Multinomial logistic regression; accuracy on each test set."""
    g = torch.Generator().manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
    W = (torch.randn(Xtr.shape[1], NV, generator=g) * 0.01).requires_grad_(); b = torch.zeros(NV, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05, weight_decay=decay)
    Z = (Xtr - mu) / sd
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(Z @ W + b, ytr); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return [float(((((X - mu) / sd) @ W + b).argmax(1) == y).float().mean()) for X, y in Xte_list]


def probe(K, conf, n_train=600, n_test=300, per_held=5, seed=0):
    """Can each part's value be read from the message, and does the reading carry over to kinds never seen?

    For each part, maps where only that part is needed (setting 'one') and maps where all four are needed
    ('all').  The probe is trained on messages for half the tail kinds and tested on the other half (seen in
    training by the agents, not by the probe) and on the held-out kinds (never seen by the agents).  Chance
    is 0.2; 'majority' is the best constant guess on the held-out set."""
    rng = np.random.default_rng(seed)
    tail = rng.permutation(TAIL_KINDS.numpy()); a, b = tail[:len(tail) // 2], tail[len(tail) // 2:]
    out = {}
    for setting in ('one', 'all'):
        res = {}
        for i in range(NP):
            def msgs(kinds, s):
                kinds = torch.as_tensor(kinds)
                need = torch.zeros(len(kinds), NP, dtype=torch.bool)
                if setting == 'one': need[:, i] = True
                else: need[:] = True
                return message_features(messages(K, conf, kinds, need, seed=s)), parts(kinds)[:, i]
            Xtr, ytr = msgs(rng.choice(a, n_train), seed + 1 + i)
            Xs, ys = msgs(rng.choice(b, n_test), seed + 11 + i)
            Xh, yh = msgs(np.repeat(HELD_KINDS.numpy(), per_held), seed + 21 + i)
            seen, held = linear_probe(Xtr, ytr, [(Xs, ys), (Xh, yh)], seed=seed)
            res[PART_NAMES[i]] = dict(seen=round(seen, 3), held_out=round(held, 3),
                                      majority=round(float(torch.bincount(yh, minlength=NV).max()) / len(yh), 3))
        res['mean_seen'] = round(float(np.mean([res[n]['seen'] for n in PART_NAMES])), 3)
        res['mean_held_out'] = round(float(np.mean([res[n]['held_out'] for n in PART_NAMES])), 3)
        out[setting] = res
    return out


def count_code(K, conf, n_train=3000, n_test=1200, seed=0):
    """Is how often a symbol appears a sum of contributions, one per part value of the target?  For each symbol
    used at least 0.2 times a message on average: R2 of an additive model fitted on tail kinds, on fresh tail
    kinds and on held-out kinds (one-part maps, the needed part at random).  A graded code can carry over to
    new kinds without any one symbol or position standing for a value."""
    rng = np.random.default_rng(seed)
    def data(pool, n, s):
        kinds = torch.as_tensor(rng.choice(pool, n)); i = torch.as_tensor(rng.integers(0, NP, n))
        need = torch.zeros(n, NP, dtype=torch.bool); need[torch.arange(n), i] = True
        ms = messages(K, conf, kinds, need, seed=s)
        X = torch.cat((torch.nn.functional.one_hot(parts(kinds), NV).flatten(1).float(), torch.ones(n, 1)), 1)
        C = torch.tensor([[m.count(v) for v in range(VOCAB)] for m in ms]).float()
        return X, C
    tail = TAIL_KINDS.numpy()
    (X, C), (Xs, Cs), (Xh, Ch) = data(tail, n_train, seed + 1), data(tail, n_test, seed + 2), data(HELD_KINDS.numpy(), n_test, seed + 3)
    out = {}
    for v in range(VOCAB):
        if float(C[:, v].mean()) < 0.2: continue
        w = torch.linalg.lstsq(X, C[:, v:v + 1]).solution
        r2 = lambda X, y: 1 - float(((X @ w)[:, 0] - y).pow(2).mean() / max(float(y.var()), 1e-9))
        out[str(v)] = dict(mean=round(float(C[:, v].mean()), 2), r2_seen=round(r2(Xs, Cs[:, v]), 3), r2_held_out=round(r2(Xh, Ch[:, v]), 3),
                           effects={f'{PART_NAMES[i]} {PARTS[i][k]}': round(float(w[i * NV + k]), 2) for i in range(NP) for k in range(NV)})
    best = max(out.values(), key=lambda x: x['r2_held_out'], default=None)
    return dict(symbols=out, best_r2_held_out=None if best is None else best['r2_held_out'])


# ---------------------------------------------------------------------------------------------- verdict
def analyse(run, silent_run=None):
    run = Path(run); K, Fos, conf = load(run)
    res = dict(config=conf, returns={})
    for nm, controls in (('normal', ()), ('blocked', ('block',)), ('shuffled', ('shuffle',))):
        res['returns'][nm] = returns(K, Fos, conf, controls)
    res['returns']['held_out'] = returns(K, Fos, conf, held_out='only')
    res['returns']['held_out_blocked'] = returns(K, Fos, conf, ('block',), held_out='only')
    if silent_run:
        sK, sF, sconf = load(silent_run)
        res['returns']['silent_control'] = returns(sK, sF, dict(sconf, mode=conf['mode']))
    if not conf['silent'] and not conf.get('oracle'): res['language'] = language(K, Fos, conf)
    if not conf['silent']: res['probe'] = dict(probe(K, conf), counts=count_code(K, conf))   # added measures, not pass lines
    (run / 'analysis.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def verdict(r):
    R, L = r['returns'], r.get('language'); v = {}
    v['1_useful'] = R['normal']['right'] - R['blocked']['right'] >= 0.3
    v['2_new_objects'] = R['held_out']['right'] - R['held_out_blocked']['right'] >= 0.3
    if L:
        v['3_part_words'] = L['n_part_words'] >= 15
        two = R['normal']['right_by_parts_needed'].get(2, 0) - R['blocked']['right_by_parts_needed'].get(2, 0)
        v['4_combination'] = L['combination']['both_words'] >= 0.5 and two >= 0.3
        v['5_words_vs_descriptions'] = L['head_length'] < L['tail_length'] and L['head_stability'] >= 0.8 \
            and L['changes_with_need'] >= 0.5
    return v


def line(nm, r):
    R, L, v = r['returns'], r.get('language') or {}, verdict(r)
    s = (f"{nm:14s} right {R['normal']['right']:.2f} blk {R['blocked']['right']:.2f} shuf {R['shuffled']['right']:.2f} "
         f"silent {R.get('silent_control', {}).get('right', float('nan')):.2f} | head {R['normal']['right_head']:.2f} "
         f"tail {R['normal']['right_tail']:.2f} | by parts needed {R['normal']['right_by_parts_needed']} | "
         f"held-out {R['held_out']['right']:.2f} vs blk {R['held_out_blocked']['right']:.2f}")
    if L:
        c, sy = L['combination'], L['synthesis']
        s += (f" | part words {L['n_part_words']}/20 | both words {c['both_words']:.2f} order {c['order_consistency']} | "
              f"changes {L['changes_with_need']:.2f} holds {L['holds_needed_word']:.2f} | head len {L['head_length']:.0f} "
              f"stable {L['head_stability']:.2f} tail len {L['tail_length']:.0f} | topsim {L['topsim']:.2f} posdis "
              f"{L['posdis']:.2f} bosdis {L['bosdis']:.2f} | synthesis covered {sy['covered']:.2f} right {sy['right']}")
    pr = r.get('probe')
    if pr: s += (f" | probe one-part seen {pr['one']['mean_seen']:.2f} held {pr['one']['mean_held_out']:.2f}, "
                 f"all-parts seen {pr['all']['mean_seen']:.2f} held {pr['all']['mean_held_out']:.2f} (chance 0.20), "
                 f"count code R2 held {pr['counts']['best_r2_held_out']}")
    return s + ' | ' + ' '.join(f"{k}={'PASS' if x else 'fail'}" for k, x in v.items())


def summarise(root):
    root = Path(root); out = {}
    for run in sorted(p for p in root.iterdir() if p.is_dir() and (p / 'checkpoint.pt').exists() and not p.name.startswith('silent')):
        seed = run.name.rsplit('_', 1)[1]; silent = root / f'silent_{seed}'
        r = analyse(run, silent if (silent / 'checkpoint.pt').exists() else None)
        out[run.name] = dict(verdict=verdict(r), returns=r['returns'], language=r.get('language'))
        print(line(run.name, r), flush=True)
    (root / 'summary.json').write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--summarise'); p.add_argument('--run'); p.add_argument('--silent-run')
    p.add_argument('--probe', nargs='+', help='only the probe, for these runs (adds it to their analysis.json)')
    a = p.parse_args()
    if a.probe:
        for run in a.probe:
            K, Fos, conf = load(run); pr = dict(probe(K, conf), counts=count_code(K, conf)); f = Path(run) / 'analysis.json'
            if f.exists(): d = json.loads(f.read_text()); d['probe'] = pr; f.write_text(json.dumps(d, indent=1, default=float))
            print(Path(run).name, json.dumps(pr), flush=True)
        raise SystemExit
    if a.summarise: summarise(a.summarise)
    else:
        r = analyse(a.run, a.silent_run); print(line(Path(a.run).name, r))
