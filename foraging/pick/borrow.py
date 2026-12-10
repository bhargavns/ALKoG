"""Borrowing check (8 Dec).  When agents describe a departure of the late noun with an OLD noun ("old noun +
modifier"), does that still work when the map also holds the object the words literally describe?

For each speaker and each one-part departure of the late noun (pool newnoun1):
  1. normal map: what it says; the noun it uses: the late noun's own, an old one (borrowed), or none.
  2. lookalike map: one foil replaced by the old noun's typical object with the target's departure (the object
     "old noun + modifier" literally names; for a borrowed message only).  The speaker sees this map too and may
     change its words.
  3. control map: the same foil replaced by an unrelated typical object instead.
Listeners: the other agents, greedy.  Speakers: greedy, and the thinking speaker (phrase memory from the other
agents' greedy messages, as in stage 0).  No training.

    python -m foraging.pick.borrow results/pick/E4/new_noun_s0 --device cpu
"""
import argparse, json
import torch
from .train import load
from .measure import Battery, strip
from .world import TYP
from .think import PhraseMemory, think


def noun_of(tok, S, STOP, new):
    """per message: 'own' (has the late noun), 'borrowed' (another noun symbol), 'none'."""
    out, X = [], []
    for m in tok.tolist():
        m = [x for x in m[:m.index(STOP)] if True] if STOP in m else m
        ns = [x for x in m if x < S]
        if new in ns: out.append('own'); X.append(-1)
        elif ns: out.append('borrowed'); X.append(ns[0])
        else: out.append('none'); X.append(-1)
    return out, torch.tensor(X)


def with_object(world, ep, slot, O):
    """ep with objs[b, slot[b]] = O[b] (features redone; roles kept)."""
    e = dict(ep); objs = ep['objs'].clone(); r = torch.arange(len(slot))
    objs[r, slot] = O
    f = world.features(objs); e['objs'] = objs; e['map_feats'] = f; e['lis_in'] = f
    return e


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--device', default='cpu')
    p.add_argument('--n', type=int, default=300); p.add_argument('--k', type=int, default=16); p.add_argument('--open', action='store_true')
    a = p.parse_args(); d = a.device
    agents, cfg, world, ck = load(a.run, d)
    wc = cfg.world; S = wc.n_shapes; new = S - 1; N = len(agents)
    b = Battery(wc, cfg.seed, d, a.n); W = b.w; STOP = b.STOP; proto = W.K.proto.to(d)
    # phrase memory for the thinking speaker: what the other agents say for typical, trained and late-noun typical objects
    trees = []
    for i in range(N):
        mem = PhraseMemory(wc.n_vocab(), d, cfg.memory_half_life if hasattr(cfg, 'memory_half_life') else 500)
        for name in ('typical', 'train1'):
            ep = b.build('lex_' + name, b.pools(0)[name], len(b.pools(0)[name]), 0, 'typical')
            for j in range(N):
                if j != i: mem.hear(agents[j].speak(ep, greedy=True)[0], torch.ones(len(ep['tidx']), dtype=torch.bool, device=d))
        O = b.objs(((W.K.status == TYP) & ~b.main).nonzero()[:, 0])
        ep = b.build('lex_newnoun1', O, 40, 0, 'typical')     # 40 maps: as often heard as an old noun (1 map put it under the 1% line)
        for j in range(N):
            if j != i: mem.hear(agents[j].speak(ep, greedy=True)[0], torch.ones(len(ep['tidx']), dtype=torch.bool, device=d))
        trees.append(mem.tree(5, wc.max_len, 4000, open_first=a.open))
    print('tree sizes', [len(t['tok']) for t in trees])
    P = b.pools(0)['newnoun1']
    ep0 = b.build('newnoun1', P, a.n, 0, 'typical')
    B = len(ep0['tidx']); r = torch.arange(B, device=d)
    # the foil to replace: the last slot that is not the target
    nt = torch.arange(wc.n_obj, device=d)[None].expand(B, -1) != ep0['tidx'][:, None]
    slot = (nt.long() * torch.arange(wc.n_obj, device=d)[None]).argmax(1)
    T = ep0['T']; dq = T[:, 1:4] != proto[T[:, 0]]; q = dq.long().argmax(1)        # the departing part
    g = torch.Generator().manual_seed(7)
    def hear(spk, ep, tok):
        others = [j for j in range(N) if j != spk]; owner = torch.arange(B, device=d) * len(others) // B
        pick = torch.zeros(B, dtype=torch.long, device=d)
        for m, j in enumerate(others):
            sl = owner == m; pick[sl] = agents[j].listener(ep['lis_in'][sl], tok[sl])[0].argmax(-1)
        return pick == ep['tidx'], pick
    res = {}; examples = []
    for mode in ('greedy', 'thinking'):
        R = dict(normal=[], kind=[], look_right=[], look_fooled=[], look_kind=[], control_right=[], n_borrowed=0)
        for i in range(N):
            say = (lambda ep: agents[i].speak(ep, greedy=True)[0]) if mode == 'greedy' else \
                  (lambda ep: think(agents[i], ep, trees[i], 'think', 0.1, a.k, half=False)[0])
            tok = say(ep0); ok, _ = hear(i, ep0, tok); kind, X = noun_of(tok, S, STOP, new); X = X.to(d)
            R['normal'].append(ok.float()); R['kind'] += kind
            bor = X >= 0
            if not bor.any(): continue
            Xc = X.clamp_min(0)
            look = torch.cat((Xc[:, None], proto[Xc], torch.zeros(B, 1, dtype=torch.long, device=d)), 1)
            look[r, 1 + q] = T[r, 1 + q]                                                      # old noun + the same modifier
            other = (Xc + 1 + torch.randint(S - 2, (B,), generator=g).to(d)) % (S - 1)       # an unrelated old noun
            other = torch.where(other == Xc, (other + 1) % (S - 1), other)
            ctrl = torch.cat((other[:, None], proto[other], torch.zeros(B, 1, dtype=torch.long, device=d)), 1)
            epL = with_object(W, ep0, slot, look); epC = with_object(W, ep0, slot, ctrl)
            tL = say(epL); okL, pickL = hear(i, epL, tL); kL, _ = noun_of(tL, S, STOP, new)
            tC = say(epC); okC, _ = hear(i, epC, tC)
            R['look_right'].append(okL[bor].float()); R['look_fooled'].append((pickL == slot)[bor].float())
            R['look_kind'] += [k for k, bb in zip(kL, bor.tolist()) if bb]; R['control_right'].append(okC[bor].float())
            R['n_borrowed'] += int(bor.sum())
            R.setdefault('normal_on_borrowed', []).append(ok[bor].float())
            if mode == 'thinking' and len(examples) < 12:
                for e_ in bor.nonzero()[:, 0][:3].tolist():
                    examples.append(dict(speaker=i, target=W.K.name(T[e_].tolist()) if hasattr(W.K, 'name') else T[e_].tolist(),
                                         normal=strip(tok[e_:e_ + 1], STOP)[0], lookalike_obj=look[e_].tolist(),
                                         with_lookalike=strip(tL[e_:e_ + 1], STOP)[0], right_normal=bool(ok[e_]), right_lookalike=bool(okL[e_])))
        c = lambda xs: round(float(torch.cat(xs).mean()), 3) if xs else None
        K = R['kind']; LK = R['look_kind']
        res[mode] = dict(right_normal_all=c(R['normal']), share=dict((k, round(K.count(k) / len(K), 3)) for k in ('own', 'borrowed', 'none')),
                         n_borrowed=R['n_borrowed'], right_normal_borrowed=c(R.get('normal_on_borrowed', [])),
                         right_with_lookalike=c(R['look_right']), picked_the_lookalike=c(R['look_fooled']),
                         right_with_control=c(R['control_right']),
                         with_lookalike_now_says=dict((k, round(LK.count(k) / max(1, len(LK)), 3)) for k in ('own', 'borrowed', 'none')))
        print(mode, json.dumps(res[mode]), flush=True)
    res['examples'] = examples
    json.dump(res, open('results/pick/borrow/' + a.run.replace('\\', '/').rstrip('/').split('/')[-1] + ('_open' if a.open else '') + '.json', 'w'), indent=1)
    for e_ in examples: print(e_)


if __name__ == '__main__':
    main()
