"""Self-listening check, no training: can an agent's own listener tell it what to say about an unseen kind?

For every test map the speaker (who sees the map) tries candidate messages on ITS OWN listener and says the one
that makes its own listener most sure of the target.  The other agents then listen, as in the battery.
  exhaustive: every message of up to `--len` symbols.
  sampled:    `--k` messages sampled from its own speaker, plus its greedy one (can its own guesses hold the answer?).
Compared with the greedy speaker and the adults' description on the same maps (the battery's own maps).

    python -m foraging.pick.selflisten results/pick/E1/C_minimal_s0 [more runs] --len 3
"""
import argparse, itertools, json
import torch
from .train import load
from .measure import Battery, strip


@torch.no_grad()
def choose(agent, ep, cands, chunk=8, len_cost=1e-3, imagined=0, g=None):
    """cands [M, L] -> for each episode the candidate its own listener likes best [B, L], and that listener's P(target).
    imagined > 0: the message must also work on that many imagined maps (the same target among the objects of
    another episode's map), so a string that only happens to work on this map loses."""
    B, M = len(ep['tidx']), len(cands); STOP = agent.listener.vocab
    ln = (cands != STOP).sum(1).float(); r = torch.arange(B, device=cands.device)
    maps = [(ep['lis_in'], ep['tidx'])]
    for _ in range(imagined):
        pm = torch.randperm(B, device=cands.device, generator=g)
        li = ep['lis_in'][pm].clone(); ti = ep['tidx'][pm]
        li[r, ti] = ep['lis_in'][r, ep['tidx']]                                             # the target takes that map's target place
        maps.append((li, ti))
    best, conf = [], []
    for s in range(0, B, chunk):
        tot = 0
        for n, (L, T) in enumerate(maps):
            li = L[s:s + chunk]; e = len(li)
            lg, _ = agent.listener(li[:, None].expand(-1, M, -1, -1).reshape(e * M, *li.shape[1:]), cands.repeat(e, 1))
            lp = lg.log_softmax(-1).view(e, M, -1).gather(2, T[s:s + chunk, None, None].expand(-1, M, 1)).squeeze(2)
            if n == 0: real = lp
            tot = tot + (lp if n == 0 else lp / max(imagined, 1))
        j = (tot - len_cost * ln[None]).argmax(1)
        best.append(cands[j]); conf.append(real[torch.arange(e), j].exp())
    return torch.cat(best), torch.cat(conf)


@torch.no_grad()
def choose_sampled(agent, ep, k, L):
    """Rerank k sampled messages (and the greedy one) per episode with the agent's own listener."""
    B = len(ep['tidx']); STOP = agent.listener.vocab
    toks = [agent.speak(ep, greedy=True)[0]] + [agent.speak(ep)[0] for _ in range(k)]
    T = torch.stack(toks, 1)                                                               # [B, k+1, Lmax]
    K1 = T.shape[1]
    lg, _ = agent.listener(ep['lis_in'][:, None].expand(-1, K1, -1, -1).reshape(B * K1, *ep['lis_in'].shape[1:]), T.view(B * K1, -1))
    lp = lg.log_softmax(-1).view(B, K1, -1).gather(2, ep['tidx'][:, None, None].expand(-1, K1, 1)).squeeze(2)
    ln = (T != STOP).sum(2).float()
    j = (lp - 1e-3 * ln).argmax(1)
    return T[torch.arange(B), j]


@torch.no_grad()
def heard(agents, spk, ep, tok):
    """Share right when the other agents hear tok (in blocks, as in the battery)."""
    B = len(ep['tidx']); d = tok.device
    others = [j for j in range(len(agents)) if j != spk]
    owner = torch.arange(B, device=d) * len(others) // B
    pick = torch.zeros(B, dtype=torch.long, device=d)
    for m, j in enumerate(others):
        sl = owner == m
        pick[sl] = agents[j].listener(ep['lis_in'][sl], tok[sl])[0].argmax(-1)
    return (pick == ep['tidx'])


def pad(tok, L, STOP):
    if tok.shape[1] >= L: return tok
    return torch.cat((tok, torch.full((len(tok), L - tok.shape[1]), STOP, dtype=torch.long, device=tok.device)), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+'); p.add_argument('--len', type=int, default=3); p.add_argument('--k', type=int, default=64)
    p.add_argument('--n', type=int, default=512); p.add_argument('--device', default='cuda'); p.add_argument('--out', default=None)
    p.add_argument('--show', type=int, default=8); p.add_argument('--imagined', type=int, default=4)
    a = p.parse_args()
    rows = []
    for run in a.runs:
        agents, cfg, world, ck = load(run, a.device)
        wc = cfg.world; V, Lmax = wc.n_vocab(), wc.max_len; STOP = V
        if not wc.sees_map: print(run, ': the speaker does not see the map; skipped'); continue
        cands = [list(m) + [STOP] * (Lmax - n) for n in range(1, a.len + 1) for m in itertools.product(range(V), repeat=n)]
        cands = torch.tensor(cands, device=a.device)
        b = Battery(wc, cfg.seed, a.device, a.n)
        released, noun = ck.get('released', 0), ck.get('noun', 'free')
        P = b.pools(released)
        res = {}
        for pool in ('train1', 'held1'):
            ep = b.build(pool, P[pool], a.n, released, noun); ok = ep['valid']
            ref = b.A.messages(ep)
            acc = {k: [] for k in ('greedy', 'adults', 'self_exhaustive', 'self_imagined', 'self_phrases', 'self_sampled')}
            extra = dict(same_as_adults_exh=[], same_as_adults_greedy=[], changed=[], own_conf=[], length=[])
            shown = []
            for i, ag in enumerate(agents):
                g = ag.speak(ep, greedy=True)[0]
                ex, conf = choose(ag, ep, cands)
                im, _ = choose(ag, ep, cands, imagined=a.imagined, g=torch.Generator(device=a.device).manual_seed(7 + i))
                extra.setdefault('same_as_adults_img', []).append(sum(x == y for x, y in zip(strip(im, STOP), strip(ref, STOP))) / len(ref))
                # only strings made of the agent's own pieces: its first symbols, and adjacent pairs it says for trained kinds
                own = [m for k in ('typical', 'train1') for m in strip(ag.speak(b.build('lex_' + k, P[k], len(P[k]), released, noun), greedy=True)[0], STOP)]
                first = {m[0] for m in own if m}; pairs = {x for m in own for x in zip(m, m[1:])}
                keep = torch.tensor([c[0] in first and all(x in pairs for x in zip(c, c[1:]) if x[1] != STOP)
                                     for c in cands.tolist()], device=a.device)
                ph, _ = choose(ag, ep, cands[keep]); extra.setdefault('n_phrases', []).append(int(keep.sum()))
                extra.setdefault('same_as_adults_phr', []).append(sum(x == y for x, y in zip(strip(ph, STOP), strip(ref, STOP))) / len(ref))
                sm = choose_sampled(ag, ep, a.k, Lmax)
                for k, t in (('greedy', g), ('adults', pad(ref, Lmax, STOP)), ('self_exhaustive', ex), ('self_imagined', im), ('self_phrases', ph), ('self_sampled', sm)):
                    acc[k].append(float(heard(agents, i, ep, t)[ok].float().mean()))
                R, G, E = strip(ref, STOP), strip(g, STOP), strip(ex, STOP)
                extra['same_as_adults_exh'].append(sum(x == y for x, y in zip(E, R)) / len(R))
                extra['same_as_adults_greedy'].append(sum(x == y for x, y in zip(G, R)) / len(R))
                extra['changed'].append(sum(x != y for x, y in zip(E, G)) / len(R))
                extra['own_conf'].append(float(conf.mean())); extra['length'].append(sum(map(len, E)) / len(E))
                if i == 0:
                    for r in range(min(a.show, len(R))):
                        shown.append(dict(target=ep['T'][r].tolist(), adults=R[r], greedy=G[r], self=E[r], imagined=strip(im, STOP)[r], phrases=strip(ph, STOP)[r]))
            mean = lambda xs: round(sum(xs) / len(xs), 3)
            res[pool] = dict({k: mean(v) for k, v in acc.items()}, **{k: mean(v) for k, v in extra.items()}, examples=shown)
            r = res[pool]
            print(f"{run} | {pool}: greedy {r['greedy']:.2f}  adults {r['adults']:.2f}  SELF exhaustive {r['self_exhaustive']:.2f}  SELF +imagined maps {r['self_imagined']:.2f} (= adults' {r['same_as_adults_img']:.2f})  SELF own-phrases {r['self_phrases']:.2f} (n={r['n_phrases']:.0f}, = adults' {r['same_as_adults_phr']:.2f})  "
                  f"SELF sampled(k={a.k}) {r['self_sampled']:.2f} | self = adults' message {r['same_as_adults_exh']:.2f} "
                  f"(greedy {r['same_as_adults_greedy']:.2f})  changed {r['changed']:.2f}  own P(target) {r['own_conf']:.2f}  len {r['length']:.2f}", flush=True)
            for s in shown: print('     ', s)
        rows.append(dict(run=run, candidates=len(cands), **res))
    if a.out:
        with open(a.out, 'w') as f: json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
