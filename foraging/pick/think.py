"""The thinking speaker (notes/plan_experiments.md, M1b): a phrase memory and a thought before speaking.

Phrase memory.  Each agent counts the first symbols and the adjacent pairs of messages it heard as a listener
and then picked right (it understood them and the world agreed).  Counts fade with a half-life of `half_life`
updates.  A first symbol is *heard* when it is at least `min_first` of all first symbols; a pair (x, y) when it is
at least `min_pair` of what follows x.  The memory knows nothing of nouns, parts or values.

Candidates.  Every string of up to `max_len` symbols that starts with a heard first symbol and continues by heard
pairs, kept as a tree (each string's prefix is its parent).  Above `cap` strings, each depth keeps the strings the
memory finds most frequent.

A thought.  For each episode the agent scores every candidate and its own speaker's greedy message and `k` samples:
    think          log P(own listener picks the target | m) + beta * log P(own speaker says m) - 1e-3 * length
    samples_only   the same score over the speaker's greedy message and samples only (control)
    random_phrase  log P(own speaker says m) + Gumbel noise over the same candidates: the speaker's own preference
                   among heard phrases, no listener (control)
and says the best.  Nothing here has a gradient.
"""
import math
import torch
from .world import kind_id


class PhraseMemory:
    def __init__(self, vocab, device, half_life=500, min_first=0.01, min_pair=0.02):
        self.V, self.dev = vocab, device
        self.first = torch.zeros(vocab, device=device); self.pairs = torch.zeros(vocab, vocab, device=device)
        self.decay = 0.5 ** (1 / half_life); self.min_first, self.min_pair = min_first, min_pair
        self.version = 0

    def reset(self):
        self.first.zero_(); self.pairs.zero_(); self.version += 1

    @torch.no_grad()
    def hear(self, tok, ok):
        """tok [B, L] messages heard; ok [B] bool: picked right.  Call once per update (also when nothing was heard)."""
        self.first.mul_(self.decay); self.pairs.mul_(self.decay); self.version += 1
        if not ok.any(): return
        t = tok[ok]; V = self.V
        alive = (t != V).long().cumprod(1).bool()                           # symbols before the first STOP
        self.first += torch.bincount(t[:, 0][alive[:, 0]], minlength=V)[:V].float()
        both = alive[:, :-1] & alive[:, 1:]
        x, y = t[:, :-1][both], t[:, 1:][both]
        self.pairs += torch.bincount(x * V + y, minlength=V * V)[:V * V].view(V, V).float()

    def heard(self):
        """first [V] bool, pairs [V, V] bool, and P(next | x) for ranking."""
        tf = self.first.sum()
        first = self.first >= self.min_first * tf if tf > 0 else torch.zeros_like(self.first, dtype=torch.bool)
        row = self.pairs.sum(1, keepdim=True)
        cond = self.pairs / row.clamp_min(1e-9)
        return first, (cond >= self.min_pair) & (self.pairs > 0), cond

    def size(self):
        f, p, _ = self.heard(); return int(f.sum()), int(p.sum())

    @torch.no_grad()
    def tree(self, max_len, L, cap=4000, open_first=False):
        """The candidates as a tree: tok [M, L] (padded with STOP), parent [M] (-1 for depth 1), depth [M]."""
        V = self.V; first, pairs, cond = self.heard()
        f = first.nonzero()[:, 0]
        if len(f) == 0: return None
        pf = (self.first[f] / self.first[f].sum()).log()
        strings, parent, depth = [], [], []
        layer = [(int(s),) for s in f.tolist()]; score = pf.tolist(); par = [-1] * len(layer)
        nxt = [pairs[x].nonzero()[:, 0].tolist() for x in range(V)]
        lc = cond.clamp_min(1e-12).log().tolist()
        if open_first:                       # any heard first symbol may take what follows SOME heard first symbol
            pool_c = cond[f].mean(0); pool = pairs[f].any(0).nonzero()[:, 0].tolist()
            plc = pool_c.clamp_min(1e-12).log().tolist()
        per_depth = max(1, cap // max_len)
        for d in range(1, max_len + 1):
            room = max(per_depth, cap - len(strings))
            if len(layer) > room:                                           # keep the most frequent strings of this depth
                keep = sorted(sorted(range(len(layer)), key=lambda i: -score[i])[:room])
                layer = [layer[i] for i in keep]; score = [score[i] for i in keep]; par = [par[i] for i in keep]
            base = len(strings)
            strings += layer; parent += par; depth += [d] * len(layer)
            if d == max_len: break
            new, ns, np_ = [], [], []
            for i, m in enumerate(layer):
                if open_first and d == 1:
                    for y in pool: new.append(m + (y,)); ns.append(score[i] + plc[y]); np_.append(base + i)
                    continue
                for y in nxt[m[-1]]:
                    new.append(m + (y,)); ns.append(score[i] + lc[m[-1]][y]); np_.append(base + i)
            if not new: break
            layer, score, par = new, ns, np_
        tok = torch.full((len(strings), L), V, dtype=torch.long)
        for i, m in enumerate(strings): tok[i, :len(m)] = torch.tensor(m)
        return dict(tok=tok.to(self.dev), parent=torch.tensor(parent, device=self.dev), depth=torch.tensor(depth, device=self.dev))


@torch.no_grad()
def listener_logp_all(listener, lis_in, tidx, cand, budget=6e7, half=False):
    """log P(listener picks the target) for every episode x every candidate: [e, M].  Same numbers as
    listener(lis_in, tok) row by row, computed without repeating the maps (the first layers are split)."""
    if hasattr(listener, 'logp_all'): return listener.logp_all(lis_in, tidx, cand, budget=budget, half=half)   # M1e readers
    e, n, _ = lis_in.shape; M = len(cand)
    m = listener.hear(cand)                                              # [M, width]
    o1, o2 = listener.obj[0], listener.obj[2]; s1, s2 = listener.score[0], listener.score[2]
    D = lis_in.shape[-1]; H = o1.out_features
    A = lis_in @ o1.weight[:, :D].T + o1.bias                            # [e, n, H]
    Bm = m @ o1.weight[:, D:].T                                          # [M, H]
    Sm = m @ s1.weight[:, 2 * H:].T + s1.bias                            # [M, H]
    out = torch.empty(e, M, device=lis_in.device)
    step = max(1, int(budget // (M * n * H)))
    if half:                                                             # bfloat16 for the big part (choices checked in tests)
        A, Bm, Sm = A.bfloat16(), Bm.bfloat16(), Sm.bfloat16()
        o2 = torch.nn.Linear(H, H).to(lis_in.device).bfloat16(); o2.load_state_dict(listener.obj[2].state_dict())
        s2 = torch.nn.Linear(H, 1).to(lis_in.device).bfloat16(); s2.load_state_dict(listener.score[2].state_dict())
        W1 = s1.weight.bfloat16()
    else: W1 = s1.weight
    for s in range(0, e, step):
        a = A[s:s + step]; k = len(a)
        h = torch.relu(o2(torch.relu(a[:, None] + Bm[None, :, None])))          # [k, M, n, H]
        pooled = h.mean(2)                                                      # [k, M, H]
        z = h @ W1[:, :H].T + (pooled @ W1[:, H:2 * H].T)[:, :, None] + Sm[None, :, None]
        logits = s2(torch.relu(z)).squeeze(-1).float()                          # [k, M, n]
        out[s:s + k] = logits.log_softmax(-1).gather(2, tidx[s:s + k, None, None].expand(-1, M, 1)).squeeze(2)
    return out


@torch.no_grad()
def speaker_logp_tree(speaker, ctx, tree, budget=2.5e7):
    """log P(speaker says exactly this string, then STOP) for every episode x every tree string: [e, M].
    One GRU step per tree node (prefixes are shared)."""
    e, Hd = ctx.shape; tok, parent, depth = tree['tok'], tree['parent'], tree['depth']; M = len(tok)
    V = speaker.vocab; dev = ctx.device
    last = tok[torch.arange(M, device=dev), depth - 1]                  # the node's own symbol
    out = torch.empty(e, M, device=dev)
    step = max(1, int(budget // (M * Hd)))
    order = [(depth == d).nonzero()[:, 0] for d in range(1, int(depth.max()) + 1)]
    for s in range(0, e, step):
        c = ctx[s:s + step]; k = len(c)
        bos = torch.full((k,), V + 1, dtype=torch.long, device=dev)
        h0 = speaker.cell(torch.cat((speaker.embedding(bos), c), -1), c)               # h after BOS: gives the first symbol
        lp0 = speaker.out(h0).log_softmax(-1)                                          # [k, V+1]
        H = torch.empty(k, M, Hd, device=dev); LP = torch.empty(k, M, device=dev)
        for d, idx in enumerate(order):
            if d == 0:
                LP[:, idx] = lp0[:, last[idx]]; hp = h0[:, None].expand(-1, len(idx), -1)
            else:
                p = parent[idx]; hp = H[:, p]
                prev_lp = speaker.out(hp).log_softmax(-1)                             # [k, m, V+1]
                LP[:, idx] = LP[:, p] + prev_lp.gather(2, last[idx][None, :, None].expand(k, -1, 1)).squeeze(2)
            x = torch.cat((speaker.embedding(last[idx])[None].expand(k, -1, -1), c[:, None].expand(-1, len(idx), -1)), -1)
            H[:, idx] = speaker.cell(x.reshape(-1, x.shape[-1]), hp.reshape(-1, Hd)).view(k, len(idx), Hd)
        stop = speaker.out(H).log_softmax(-1)[..., V]                                 # then STOP
        full = depth >= speaker.max_len                                              # a full-length string needs no STOP
        out[s:s + k] = LP + torch.where(full[None], torch.zeros_like(stop), stop)
    return out


@torch.no_grad()
def think(agent, ep, tree, mode='think', beta=0.1, k=32, idx=None, len_cost=1e-3, g=None, half=True, top=0, top_rows=8192, anchor=None, audience=None, audience_rule='mean', partner=None, familiar=None):
    """The thought for the episodes idx of a batch (all if None): tokens [e, L] and the own listener's P(target).
    top > 0 (mode 'think' only): the own listener checks only the `top` tree phrases its own speaker finds likeliest
    (plus the greedy message and the k samples), not every tree phrase. top >= the tree size gives the full thought.
    The listener scores those phrases in chunks of at most `top_rows` messages (a training batch thinks ~1,000
    episodes at once: 64 phrases each in one pass do not fit in a run's GPU memory).
    anchor (M1h): (slow store, weight gamma); the score gains gamma * store.anchor(m, target) (recall.py SlowStore).
    audience (11 Dec, bare noun): listeners of the other agents; with top > 0 the listener term of the score is their
    log P(target | m), combined by audience_rule ('mean' or 'min'), in place of the own listener's.  A word may then
    be dropped only if the others would still understand.  None: the own listener, as before.
    partner (E6B, empathy.py): the agent's model of a partner judges the candidates, on the partner's view, in place of
    the own listener.  familiar (E6B): (Familiarity, w); the tree's phrases are ranked by the own speaker's log P plus
    w * log(1 + times heard for the target's kind), and the score gains the same term.  Both need top > 0."""
    s = (lambda x: x) if idx is None else (lambda x: x[idx])
    spk_in, mf, mm, lis_in, tidx = s(ep['spk_in']), s(ep['map_feats']), s(ep['map_mask']), s(ep['lis_in']), s(ep['tidx'])
    e = len(tidx); sp = agent.speaker; STOP = sp.vocab; dev = tidx.device
    if (partner is not None or familiar is not None) and not (top > 0 and mode == 'think'): raise ValueError('partner / familiar need mode think with top > 0')
    judge = partner if partner is not None else agent.listener
    fam = None
    if familiar is not None and familiar[1] != 0: fam, fw = familiar; kinds = kind_id(s(ep['T']))
    ctx = sp.see(spk_in, mf, mm)
    toks = [sp(ctx, greedy=True)[0]] + [sp(ctx)[0] for _ in range(k)]
    S = torch.stack(toks, 1)                                                         # [e, k+1, L]
    K1 = S.shape[1]; L = S.shape[2]
    lis_lp_s = judge(lis_in[:, None].expand(-1, K1, -1, -1).reshape(e * K1, *lis_in.shape[1:]), S.view(e * K1, L))[0] \
        .log_softmax(-1).view(e, K1, -1).gather(2, tidx[:, None, None].expand(-1, K1, 1)).squeeze(2)
    spk_lp_s = sp(ctx[:, None].expand(-1, K1, -1).reshape(e * K1, -1), forced=S.view(e * K1, L))[1].view(e, K1)
    len_s = (S != STOP).long().cumprod(2).sum(2).float()
    if audience and not (top > 0 and mode == 'think' and tree is not None): raise ValueError('audience needs mode think with top > 0')
    if mode == 'samples_only' or tree is None:
        lis, spk, ln, C = lis_lp_s, spk_lp_s, len_s, S
    elif top > 0 and mode == 'think':
        spk_t = speaker_logp_tree(sp, ctx, tree)                                    # [e, M]
        rank = spk_t if fam is None else spk_t + fw * fam.score(kinds, tree['tok'])
        sel = rank.topk(min(top, spk_t.shape[1]), 1).indices                         # [e, kk]: the speaker's likeliest (and most familiar) phrases
        Ct = tree['tok'][sel]; kk = sel.shape[1]                                     # [e, kk, L]
        lis_t = torch.empty(e, kk, device=dev); step = max(1, top_rows // kk)
        for a in range(0, e, step):
            b = min(e, a + step); li = lis_in[a:b]
            lis_t[a:b] = judge(li[:, None].expand(-1, kk, -1, -1).reshape((b - a) * kk, *li.shape[1:]), Ct[a:b].reshape((b - a) * kk, L))[0]                 .log_softmax(-1).view(b - a, kk, -1).gather(2, tidx[a:b, None, None].expand(-1, kk, 1)).squeeze(2)
        C = torch.cat((S, Ct), 1); lis = torch.cat((lis_lp_s, lis_t), 1)
        spk = torch.cat((spk_lp_s, spk_t.gather(1, sel)), 1); ln = torch.cat((len_s, tree['depth'].float()[sel]), 1)
        if audience:                                                                 # the others judge every candidate
            kc = C.shape[1]; step = max(1, top_rows // kc); per = []
            for ls in audience:
                o = torch.empty(e, kc, device=dev)
                for a in range(0, e, step):
                    b = min(e, a + step); li = lis_in[a:b]
                    o[a:b] = ls(li[:, None].expand(-1, kc, -1, -1).reshape((b - a) * kc, *li.shape[1:]), C[a:b].reshape((b - a) * kc, L))[0] \
                        .log_softmax(-1).view(b - a, kc, -1).gather(2, tidx[a:b, None, None].expand(-1, kc, 1)).squeeze(2)
                per.append(o)
            per = torch.stack(per)
            lis = per.mean(0) if audience_rule == 'mean' else per.min(0).values
    else:
        T = tree['tok']
        lis_t = listener_logp_all(agent.listener, lis_in, tidx, T, half=half) if mode != 'random_phrase' else None
        spk_t = speaker_logp_tree(sp, ctx, tree)
        len_t = tree['depth'].float()[None].expand(e, -1)
        spk = torch.cat((spk_lp_s, spk_t), 1); ln = torch.cat((len_s, len_t), 1)
        lis = None if lis_t is None else torch.cat((lis_lp_s, lis_t), 1)
        C = None
    if mode == 'random_phrase':
        u = torch.rand(spk.shape, device=dev, generator=g).clamp(1e-9, 1 - 1e-9)
        score = spk - (-u.log()).log()
    else:
        score = lis + beta * spk - len_cost * ln
        if fam is not None: score = score + fw * fam.score(kinds, C)       # C is set whenever familiar is (top > 0)
        if anchor is not None and anchor[1] != 0:                                    # M1h: what the slow store says the words were about
            store, gamma = anchor; tf = spk_in[:, :store.gm.shape[0]]                   # the speaker knows the target's features
            an = store.anchor(C, tf) if C is not None else torch.cat((store.anchor(S, tf), store.anchor(tree['tok'], tf)), 1)
            score = score + gamma * an
    j = score.argmax(1)
    if C is None:
        out = torch.where((j < K1)[:, None], S[torch.arange(e, device=dev), j.clamp_max(K1 - 1)], tree['tok'][(j - K1).clamp_min(0)])
    else:
        out = C[torch.arange(e, device=dev), j]
    own = agent.listener(lis_in, out)[0].softmax(-1).gather(1, tidx[:, None]).squeeze(1)
    return out, own
