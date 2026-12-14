"""Where do the parts live in a message?  Run as  python -m foraging.pick.parts_code <run dir> [which record, default -1].

Reads one record of <run>/language.jsonl (every agent's message for every object of the battery pools) and asks, for
each part, whether the departed value can be read off the message, using a small logistic regression on one of these
feature sets:
    symbols    the bag of symbols in the message (what the value-word test looks at)
    positions  symbol-at-position (symbol s in slot i)
    bigrams    two symbols next to each other (s then t)
    pairs      two symbols anywhere in the message, order ignored
    shape      the shape alone (a baseline: what the shape name could tell)
Only objects whose part departs from the shape's prototype count, so the shape cannot give the answer away: chance is
1 / (values - 1).  Agents aged >= 900 (school done).  Three ways to split train and test:
    across shapes   fit on every other shape, test on the left-out shape: one code shared by all shapes?
    within shape    fit and test inside one shape (objects split 4:1): a code private to each shape?
    across agents   fit on every other agent, test on the left-out agent: does everyone use the same code?
Targets: the departed value itself, and the value relative to the prototype ((value - usual) mod values), in case agents
say "one step away from the usual" rather than "red".  Also: which parts depart at all (yes/no per part, all objects).
Prints line by line and also writes <run>/parts_code.log."""
import json, os, sys, itertools, collections
import torch
from foraging.pick.world import World, WorldCfg, PART_NAMES, VALUE_NAMES, NPART

MAXLEN = 8


def feats(m, kind, V):
    if kind == 'symbols':
        return {s for s in m}
    if kind == 'positions':
        return {i * V + s for i, s in enumerate(m[:MAXLEN])}
    if kind == 'bigrams':
        return {a * V + b for a, b in zip(m, m[1:])}
    if kind == 'pairs':
        return {min(a, b) * V + max(a, b) for a, b in itertools.combinations(m, 2)} | {s * V + s for s in m}
    raise ValueError(kind)


def dim(kind, V, S):
    return dict(symbols=V, positions=MAXLEN * V, bigrams=V * V, pairs=V * V, shape=S)[kind]


def matrix(rows, kind, V, S):
    X = torch.zeros(len(rows), dim(kind, V, S))
    for i, r in enumerate(rows):
        f = {r['shape']} if kind == 'shape' else feats(r['m'], kind, V)
        X[i, list(f)] = 1.0
    return X


def fit_predict(Xtr, ytr, Xte, k, steps=300, wd=1e-3):
    if len(ytr) == 0 or len(Xte) == 0:
        return None
    W = torch.zeros(Xtr.shape[1], k, requires_grad=True); b = torch.zeros(k, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + wd * (W ** 2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        return (Xte @ W + b).argmax(1)


def score(rows, kind, target, split, V, S, k):
    """Accuracy over all held-out folds, and the folds' sizes."""
    X = matrix(rows, kind, V, S); y = torch.tensor([r[target] for r in rows])
    if split == 'across shapes':
        groups = [r['shape'] for r in rows]
    elif split == 'across agents':
        groups = [r['agent'] for r in rows]
    else:                                                     # within shape: split each shape's objects 4:1
        objs = sorted({r['obj'] for r in rows}); g = torch.Generator().manual_seed(0)
        fold = {o: int(f) for o, f in zip(objs, torch.randint(0, 5, (len(objs),), generator=g))}
        right = n = 0
        for sh in sorted({r['shape'] for r in rows}):
            for f in range(5):
                tr = [i for i, r in enumerate(rows) if r['shape'] == sh and fold[r['obj']] != f]
                te = [i for i, r in enumerate(rows) if r['shape'] == sh and fold[r['obj']] == f]
                p = fit_predict(X[tr], y[tr], X[te], k)
                if p is not None:
                    right += int((p == y[te]).sum()); n += len(te)
        return right / max(n, 1), n
    right = n = 0
    for g0 in sorted(set(groups)):
        tr = [i for i, gg in enumerate(groups) if gg != g0]; te = [i for i, gg in enumerate(groups) if gg == g0]
        p = fit_predict(X[tr], y[tr], X[te], k)
        if p is not None:
            right += int((p == y[te]).sum()); n += len(te)
    return right / max(n, 1), n


def top_features(rows, kind, q, V, P, out, k=3, min_n=20):
    """The features most tied to one departed value of part q: P(value | feature) and how often the value carries it."""
    by = collections.defaultdict(collections.Counter); tot = collections.Counter()
    for r in rows:
        tot[r['value']] += 1
        for f in feats(r['m'], kind, V):
            by[f][r['value']] += 1
    best = []
    for f, c in by.items():
        n = sum(c.values())
        if n < min_n:
            continue
        v, hit = c.most_common(1)[0]
        best.append((hit / n, hit / tot[v], f, v, n))
    best.sort(reverse=True)
    def name(f):
        if kind == 'positions':
            return f'slot{f // V}:{f % V}'
        if kind in ('bigrams', 'pairs'):
            return f'{f // V}{"-" if kind == "bigrams" else "+"}{f % V}'
        return str(f)
    for purity, cover, f, v, n in best[:k]:
        out(f'      {name(f):>10} -> {VALUE_NAMES[q][v]:<7} P(value | feature) {purity:.2f}, carried by {cover:.2f} '
            f'of {VALUE_NAMES[q][v]} objects (n {n})')


def main(run, which=-1):
    cfgj = json.load(open(os.path.join(run, 'config.json')))
    W = World(WorldCfg(**cfgj['world']), 'cpu', torch.Generator().manual_seed(3))
    P = W.proto.tolist(); NVv = W.cfg.values
    V = W.cfg.vocab; S = len(P)
    rec = [json.loads(l) for l in open(os.path.join(run, 'language.jsonl'))][which]
    log = open(os.path.join(run, 'parts_code.log'), 'w')
    def out(s):
        print(s, flush=True); log.write(s + '\n'); log.flush()
    for said in ('said_think', 'said'):
        out(f"== {run} update {rec['update']}  messages: {'thinking speaker' if said == 'said_think' else 'learned speaker'}")
        rows_all = []
        for pool, x in rec['lexicon'].items():
            if 'objs' not in x:
                continue
            for a, age in enumerate(rec['ages']):
                if age < 900:
                    continue
                for o, m in zip(x['objs'], x[said][a]):
                    rows_all.append(dict(pool=pool, agent=a, shape=o[0], obj=tuple(o[:4]), o=o, m=list(m)))
        out(f"   {len(rows_all)} messages, {len({r['agent'] for r in rows_all})} agents, "
            f"{len({r['obj'] for r in rows_all})} objects, {len({s for r in rows_all for s in r['m']})} symbols used, "
            f"mean length {sum(len(r['m']) for r in rows_all) / len(rows_all):.2f}")
        for q in range(NPART):
            rows = []
            for r in rows_all:
                sh, v = r['shape'], r['o'][1 + q]
                if sh < S and v != P[sh][q]:
                    rows.append(dict(r, value=v, rel=(v - P[sh][q]) % NVv))
            if not rows:
                continue
            base = collections.Counter(r['value'] for r in rows).most_common(1)[0][1] / len(rows)
            out(f"  part {PART_NAMES[q]}: {len(rows)} messages where it departs;  chance {1 / (NVv - 1):.2f}, "
                f"most common value {base:.2f}")
            for target in ('value', 'rel'):
                k = NVv
                for split in ('across shapes', 'within shape', 'across agents'):
                    res = []
                    for kind in ('shape', 'symbols', 'positions', 'bigrams', 'pairs'):
                        acc, n = score(rows, kind, target, split, V, S, k)
                        res.append(f'{kind} {acc:.2f}')
                    out(f"    {'value   ' if target == 'value' else 'relative'} {split:<14}: " + '  '.join(res))
            for kind in ('positions', 'pairs'):
                out(f'    strongest {kind}:')
                top_features(rows, kind, q, V, P, out)
        # which parts depart at all
        out('  which parts depart (yes / no), all objects:')
        for q in range(NPART):
            rows = [dict(r, dep=int(r['shape'] < S and r['o'][1 + q] != P[r['shape']][q])) for r in rows_all
                    if r['shape'] < S]
            base = max(sum(r['dep'] for r in rows), len(rows) - sum(r['dep'] for r in rows)) / len(rows)
            res = []
            for kind in ('symbols', 'positions', 'pairs'):
                acc, _ = score(rows, kind, 'dep', 'across shapes', V, S, 2)
                res.append(f'{kind} {acc:.2f}')
            out(f"    {PART_NAMES[q]:<8} across shapes (majority {base:.2f}): " + '  '.join(res))
    log.close()


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else -1)
