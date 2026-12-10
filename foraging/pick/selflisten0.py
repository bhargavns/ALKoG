"""Stage 0 of M1b (plan_experiments.md): the thinking speaker on finished agents, with a phrase memory.  No training.

Phrase memory of agent i = the first symbols and the adjacent pairs in what the OTHER agents say (greedy) for
typical and trained kinds (and the typical late noun, if the world has one).  Candidates = every string of up
to `--len` symbols that starts with a heard first symbol and whose adjacent pairs were all heard.
  phrases:      the agent's own listener chooses among them on the real map.
  phrases_open: the same, but any heard first symbol may be followed by whatever follows some first symbol
                (so a noun never heard with a modifier can take one).
Compared on the battery's own maps with the greedy speaker, the adults' description and the best of k samples.

    python -m foraging.pick.selflisten0 results/pick/E2_v2/compose_s0 results/pick/E4/new_noun_s0
"""
import argparse, json
import torch
from .train import load
from .measure import Battery, strip
from .world import TYP
from .selflisten import choose, choose_sampled, heard, pad


def walks(first, pairs, L, cap=60000):
    nxt = {}
    for x, y in pairs: nxt.setdefault(x, set()).add(y)
    out, layer = [], [(f,) for f in sorted(first)]
    for _ in range(L):
        out += layer
        if len(out) > cap: raise ValueError(f'more than {cap} candidates')
        layer = [m + (y,) for m in layer for y in sorted(nxt.get(m[-1], ()))]
    return out


@torch.no_grad()
def choose_prior(agent, ep, cands, betas, rows=60000, len_cost=1e-3):
    """Among cands, per episode: argmax of  log P_own-listener(target | m) + beta * log P_own-speaker(m | what it sees).
    Returns {beta: (tokens [B, L], own listener's P(target))}."""
    B, M = len(ep['tidx']), len(cands); STOP = agent.listener.vocab; chunk = max(1, rows // M)
    ln = (cands != STOP).sum(1).float(); out = {b: ([], []) for b in betas}
    for s in range(0, B, chunk):
        sl = slice(s, s + chunk); li = ep['lis_in'][sl]; e = len(li); tk = cands.repeat(e, 1)
        lg, _ = agent.listener(li[:, None].expand(-1, M, -1, -1).reshape(e * M, *li.shape[1:]), tk)
        lpl = lg.log_softmax(-1).view(e, M, -1).gather(2, ep['tidx'][sl, None, None].expand(-1, M, 1)).squeeze(2)
        ctx = agent.speaker.see(ep['spk_in'][sl], ep['map_feats'][sl], ep['map_mask'][sl])
        lps = agent.speaker(ctx[:, None].expand(-1, M, -1).reshape(e * M, -1), forced=tk)[1].view(e, M)
        for b in betas:
            j = (lpl + b * lps - len_cost * ln[None]).argmax(1)
            out[b][0].append(cands[j]); out[b][1].append(lpl[torch.arange(e), j].exp())
    return {b: (torch.cat(t), torch.cat(c)) for b, (t, c) in out.items()}


BETAS = (0.03, 0.1, 0.3, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+'); p.add_argument('--len', type=int, default=5); p.add_argument('--k', type=int, default=64)
    p.add_argument('--n', type=int, default=512); p.add_argument('--device', default='cuda'); p.add_argument('--out', default=None)
    p.add_argument('--show', type=int, default=6)
    a = p.parse_args(); d = a.device
    rows = []
    for run in a.runs:
        agents, cfg, world, ck = load(run, d)
        wc = cfg.world; V, Lmax = wc.n_vocab(), wc.max_len; STOP = V; N = len(agents)
        if not wc.sees_map: print(run, ': the speaker does not see the map; skipped'); continue
        b = Battery(wc, cfg.seed, d, a.n)
        released = b.w.K.n_release if wc.two_part > 0 else 0
        noun = 'typical' if wc.new_noun else 'free'
        P = b.pools(released)
        # what every agent says for the kinds it was trained on
        mem_pools = {k: P[k] for k in ('typical', 'train1', 'train2') if k in P}
        said = [[] for _ in range(N)]
        for k, O in mem_pools.items():
            ep = b.build('lex_' + k, O, len(O), released, noun)
            for i in range(N): said[i] += strip(agents[i].speak(ep, greedy=True)[0], STOP)
        if wc.new_noun:                                                    # the late noun's typical object
            O = b.objs(((b.w.K.status == TYP) & ~b.main).nonzero()[:, 0])
            ep = b.build('lex_newnoun1', O, len(O), released, noun)
            for i in range(N): said[i] += strip(agents[i].speak(ep, greedy=True)[0], STOP)
        cand = {}
        for i in range(N):
            others = [m for j in range(N) if j != i for m in said[j] if m]
            first = {m[0] for m in others}; pairs = {x for m in others for x in zip(m, m[1:])}
            open_pairs = pairs | {(f, y) for f in first for (x, y) in pairs if x in first}
            to_t = lambda ms: torch.tensor([list(m) + [STOP] * (Lmax - len(m)) for m in ms], device=d)
            cand[i] = dict(phrases=to_t(walks(first, pairs, a.len)), phrases_open=to_t(walks(first, open_pairs, a.len)))
        res = dict(candidates={k: round(sum(len(cand[i][k]) for i in range(N)) / N) for k in ('phrases', 'phrases_open')})
        print(f"{run} | candidates per agent: {res['candidates']}", flush=True)
        for pool in ('train1', 'held1', 'train2', 'held2', 'newnoun1'):
            if pool not in P: continue
            ep = b.build(pool, P[pool], a.n, released, noun); ok = ep['valid']
            ref = pad(b.A.messages(ep), Lmax, STOP); R = strip(ref, STOP)
            names = ('greedy', 'adults', 'phrases', 'phrases_open', 'sampled', 'sampled256') + tuple(f'prior{b}' for b in BETAS)
            acc = {k: [] for k in names}; same = {k: [] for k in names}; changed = {k: [] for k in names}; gap = {k: [] for k in names}
            shown = []
            for i, ag in enumerate(agents):
                g = ag.speak(ep, greedy=True)[0]; G = strip(g, STOP)
                toks = dict(greedy=g, adults=ref, sampled=choose_sampled(ag, ep, a.k, Lmax)); conf = {}
                toks['sampled256'] = choose_sampled(ag, ep, 256, Lmax)
                for bta, (t, c) in choose_prior(ag, ep, cand[i]['phrases_open'], BETAS).items(): toks[f'prior{bta}'], conf[f'prior{bta}'] = t, c
                for k in ('phrases', 'phrases_open'): toks[k], conf[k] = choose(ag, ep, cand[i][k], chunk=max(1, 100000 // len(cand[i][k])))
                for k in names:
                    r = float(heard(agents, i, ep, toks[k])[ok].float().mean()); acc[k].append(r)
                    S = strip(toks[k], STOP)
                    same[k].append(sum(x == y for x, y in zip(S, R)) / len(R)); changed[k].append(sum(x != y for x, y in zip(S, G)) / len(R))
                    if k in conf: gap[k].append(float(conf[k][ok].mean()) - r)             # own listener's P(target) minus the others' success
                if i == 0:
                    for r in range(min(a.show, len(R))):
                        shown.append(dict(target=ep['T'][r].tolist(), adults=R[r], greedy=G[r], phrases=strip(toks['phrases'], STOP)[r],
                                          phrases_open=strip(toks['phrases_open'], STOP)[r], prior03=strip(toks['prior0.3'], STOP)[r]))
            mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
            res[pool] = dict(right={k: mean(acc[k]) for k in names}, same_as_adults={k: mean(same[k]) for k in names},
                             changed={k: mean(changed[k]) for k in names}, own_minus_others={k: mean(gap[k]) for k in gap if gap[k]},
                             per_agent={k: [round(x, 3) for x in acc[k]] for k in names}, examples=shown)
            r = res[pool]
            print(f"{run} | {pool:8s} right: " + '  '.join(f"{k} {r['right'][k]:.2f}" for k in names)
                  + " | = adults': " + '  '.join(f"{k} {r['same_as_adults'][k]:.2f}" for k in ('greedy', 'phrases', 'sampled', 'prior0.1', 'prior0.3'))
                  + f" | changed: phrases {r['changed']['phrases']:.2f} open {r['changed']['phrases_open']:.2f}"
                  + f" | own-minus-others: {r['own_minus_others']['phrases']:.2f} / {r['own_minus_others']['phrases_open']:.2f}", flush=True)
            for s in shown: print('     ', s)
        rows.append(dict(run=run, **res))
    if a.out:
        with open(a.out, 'w') as f: json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
