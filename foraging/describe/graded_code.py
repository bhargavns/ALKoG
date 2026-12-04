"""The graded code: every number and figure in docs/graded_code.md, from the saved checkpoints.

    python -m foraging.describe.graded_code --out results/graded_code \
        --runs results/describe_diag/patient_0 results/describe_diag/tailgate_0 \
               results/describe_pilot/describe_0 results/describe_diag/oracle_0

For each run: right picks (normal, blocked, held-out), the keeper's most common messages for each part value,
the probes (part values, which part is needed, linear and non-linear), the count code (an additive model of
how often each symbol appears) and how stable a target's message is across maps.  For the first run it also
draws the training curve and the count of its best symbol against the additive prediction.
"""
from collections import Counter
from pathlib import Path
import argparse, json
import numpy as np
import torch
from foraging.objects.train import speak, play
from . import analysis as A
from .env import NP, NV, PARTS, PART_NAMES, parts


def one_part_batch(K, conf, pool, n, seed, rng):
    """n targets from `pool` on full maps where one part, chosen at random, is needed."""
    kinds = torch.as_tensor(rng.choice(pool, n)); need_part = torch.as_tensor(rng.integers(0, NP, n))
    need = torch.zeros(n, NP, dtype=torch.bool); need[torch.arange(n), need_part] = True
    return A.messages(K, conf, kinds, need, seed=seed), parts(kinds), need_part


def lexicon(K, conf, rng, per_value=40):
    """The keeper's two most common messages for each part value, on maps where only that part is needed."""
    P = parts(A.TAIL_KINDS); out = {}
    for i in range(NP):
        for v in range(NV):
            kinds = torch.as_tensor(A.pick(A.TAIL_KINDS[P[:, i] == v].tolist(), per_value, rng))
            need = torch.zeros(len(kinds), NP, dtype=torch.bool); need[:, i] = True
            ms = A.messages(K, conf, kinds, need, seed=100 * i + v)
            out[f'{PART_NAMES[i]} {PARTS[i][v]}'] = [(' '.join(map(str, m)) or '(silence)', c) for m, c in Counter(ms).most_common(2)]
    return out


def mlp_accuracy(X, y, Xt, yt, k, steps=1500, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, k))
    opt = torch.optim.Adam(net.parameters(), 3e-3, weight_decay=1e-4)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(net((X - mu) / sd), y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return float((net((Xt - mu) / sd).argmax(1) == yt).float().mean())


def probes(K, conf, rng):
    """Read-outs trained on tail kinds, tested on held-out kinds (one-part maps, needed part at random)."""
    ms, P, need = one_part_batch(K, conf, A.TAIL_KINDS.numpy(), 4000, 1, rng)
    mt, Pt, needt = one_part_batch(K, conf, A.HELD_KINDS.numpy(), 1500, 2, rng)
    X, Xt = A.message_features(ms), A.message_features(mt)
    lin = A.probe(K, conf)
    tv, tvt = P[torch.arange(len(P)), need], Pt[torch.arange(len(Pt)), needt]
    return dict(
        linear_part_values_one_part_maps=lin['one'], linear_part_values_all_part_maps=lin['all'],
        mlp_needed_part=round(mlp_accuracy(X, need, Xt, needt, NP), 3),                              # chance 0.25
        mlp_needed_part_and_value=round(mlp_accuracy(X, need * NV + tv, Xt, needt * NV + tvt, NP * NV), 3),   # chance 0.05
        mlp_part_values={PART_NAMES[i]: round(mlp_accuracy(X, P[:, i], Xt, Pt[:, i], NV), 3) for i in range(NP)},  # chance 0.2
        distinct_messages=len(set(ms)),
        common_messages=[(' '.join(map(str, m)) or '(silence)', c) for m, c in Counter(ms).most_common(8)])


def stability(K, conf, rng, n=300):
    """The same target on four maps, each needing a different part: how often all four messages are the same."""
    kinds = torch.as_tensor(rng.choice(A.TAIL_KINDS.numpy(), n)).repeat(NP)
    need = torch.zeros(n * NP, NP, dtype=torch.bool); need[torch.arange(n * NP), torch.arange(n * NP) // n] = True
    ms = A.messages(K, conf, kinds, need, seed=9)
    return round(float(np.mean([len({ms[k + n * j] for j in range(NP)}) == 1 for k in range(n)])), 3)


def returns(K, Fos, conf):
    R = {nm: A.returns(K, Fos, conf, c, held_out=h) for nm, c, h in
         (('normal', (), 'exclude'), ('blocked', ('block',), 'exclude'), ('shuffled', ('shuffle',), 'exclude'),
          ('held_out', (), 'only'), ('held_out_blocked', ('block',), 'only'))}
    return {k: round(v['right'], 3) for k, v in R.items()}


def figures(run, out, counts):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ink, muted, grid, c1, c2 = '#1f2328', '#6e7781', '#d0d7de', '#2f6fb0', '#c0573e'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': muted, 'axes.labelcolor': ink, 'xtick.color': muted,
                         'ytick.color': muted, 'axes.spines.top': False, 'axes.spines.right': False})
    curve = json.loads((run / 'curve.json').read_text()); events = json.loads((run / 'events.json').read_text())
    u = [r['update'] for r in curve]; right = [r['right'] for r in curve]; chance = [1 / r['objects'] for r in curve]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(u, right, color=c1, lw=2, label='right picks (training)')
    ax.plot(u, chance, color=muted, lw=1.5, ls='--', label='chance (1 / objects)')
    for e in events:
        if e['event'] == 'world grows':
            ax.axvline(e['update'], color=grid, lw=1, zorder=0)
            ax.text(e['update'], 0.97, str(e['objects']), ha='center', va='top', color=muted, fontsize=8)
    ax.set_ylim(0, 1); ax.set_xlabel('update'); ax.set_ylabel('share of right picks')
    ax.set_title('Patient nursery: 2,000 updates at chance, then every stage mastered (numbers: objects)', color=ink, fontsize=10, loc='left')
    ax.yaxis.grid(True, color=grid, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, loc='lower left')
    fig.tight_layout(); fig.savefig(out / 'training_curve.png', dpi=160); plt.close(fig)

    sym, info = max(counts['symbols'].items(), key=lambda kv: kv[1]['r2_held_out'])
    K, _, conf = A.load(run); rng = np.random.default_rng(5)
    ms, P, _ = one_part_batch(K, conf, A.HELD_KINDS.numpy(), 1500, 3, rng)
    eff = info['effects']
    pred = np.array([sum(eff[f'{PART_NAMES[i]} {PARTS[i][int(p[i])]}'] for i in range(NP)) for p in P])
    pred = pred + (np.mean([m.count(int(sym)) for m in ms]) - pred.mean())      # the intercept, refitted for the plot
    actual = np.array([m.count(int(sym)) for m in ms])
    jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(actual))
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.scatter(pred, actual + jitter, s=8, color=c1, alpha=0.35, linewidths=0)
    lo, hi = min(pred.min(), 0) - 0.3, max(pred.max(), actual.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], color=c2, lw=1.5)
    ax.set_xlabel(f'predicted: sum of part-value effects'); ax.set_ylabel(f'times symbol {sym} is said')
    ax.set_title(f'Never-seen kinds: R$^2$ = {info["r2_held_out"]:.2f}', color=ink, fontsize=10, loc='left')
    fig.tight_layout(); fig.savefig(out / 'count_code.png', dpi=160); plt.close(fig)


def main(runs, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); report = {}
    for i, run in enumerate(map(Path, runs)):
        K, Fos, conf = A.load(run); rng = np.random.default_rng(0)
        r = dict(config=conf, right=returns(K, Fos, conf), counts=A.count_code(K, conf), probes=probes(K, conf, rng))
        if not conf.get('oracle'): r['lexicon'] = lexicon(K, conf, rng); r['same_message_across_maps'] = stability(K, conf, rng)
        report[run.name] = r
        print(run.name, json.dumps(dict(right=r['right'], count_r2=r['counts']['best_r2_held_out'],
                                        probe=r['probes']['linear_part_values_one_part_maps']['mean_held_out'])), flush=True)
        if i == 0: figures(run, out, r['counts'])
    (out / 'report.json').write_text(json.dumps(report, indent=1, default=float))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--runs', nargs='+', required=True)
    a = p.parse_args(); main(a.runs, a.out)
