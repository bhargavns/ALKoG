"""The property battery: what the agents say and which words are heard, measured during a run.

Everything here is greedy (most likely symbol, most likely pick), uses its own world and random generator, and
never touches the training random stream.  Maps are the same at every check, so numbers are comparable in time.

Speaking (per agent), from its message for every kind in each pool:
* words: for each of the 15 values and each shape, the symbol or adjacent pair most present in the messages
  that have it and least in the others (no assumption about position or about the adults' symbols).
  `consistency` = how often a value's word is present where the value departs (W1); `leak` = how often it is
  present elsewhere; `value_words` = values whose word is present >= 0.8 and elsewhere <= 0.2; `distinct` =
  different words among them.
* `own_word[pool]` = share of unseen kinds whose message holds the agent's own word for each of its values and
  for its shape (composition when speaking, G1).  Only real words count (present >= 0.8, elsewhere <= 0.2).
* `exact[pool]` = share identical to the adults' message; `length[pool]`; `typical_bare` (markedness, G5);
  `stable` = share of messages unchanged since the last check (P1); `topsim` (do kinds whose descriptions differ
  in fewer places get messages that differ in fewer positions; rank correlation over typical and one-part trained
  kinds); `class_overlap` (share of symbols used both first in a message and later in one).
In a life cycle the summary means are over the adults, and the listening tests use adult listeners (newborns
are shown per agent, and in `trainlike.by_listener`).
Community: `agreement` between agents (P2); `match_modal` to the adults' modal lexicon (P3); `retained` from the
founders' lexicon (P4).

Thinking speaker (run with think=..., see think.py): for the pools in THINK_POOLS the agent's thought is also
heard (`thinking`, with `own_thinking` = its own listener's P(target) for the thought: a private code shows as
own_thinking well above thinking), and its messages are kept (`said_think`) with `own_word_think`, `exact_think`
and `changed_think` (share of messages the thought changed from the greedy speaker).

Listening (per agent as speaker, the others as listeners), on maps with every foil present:
* right with the learned speaker, with the adults' description, and blocked, for each pool;
* where the picks go (roles).  A pick of the value foil means the value word was not heard, of the part foil
  the part word, of the shape foil the noun; for relations a pick of the landmark means word order was not
  heard, of the twin the relation.  `heard_value` = right / (right + value-foil picks), and so on.
"""
import collections, itertools
import numpy as np
import torch
from .world import (World, R_OTHER, NV, NPART, TYP, TRAIN, HELD, RELEASE, REQ_KIND, REQ_CAT, REQ_REL, ROLE_NAMES,
                    R_TARGET, R_VALUE, R_PARTA, R_PARTB, R_SHAPE, R_LAND, R_TWIN, R_COUNT, R_CONTRAST, kind_id)
from .adults import Adults


LATE_POOLS = tuple(f'late{j}' for j in range(12))                  # M1d: the one-part variants of each late noun
THINK_POOLS = ('typical', 'train1', 'held1', 'train2', 'held2', 'fresh2', 'newnoun1', 'newnoun_met', 'newnoun_held') + LATE_POOLS + ('train3', 'held3', 'typical_many')
NOUN_POOLS = ('newnoun1', 'newnoun_met', 'newnoun_held') + LATE_POOLS
# names added later get their own seeds, so the older pools keep their maps
LATER_NAMES = ('newnoun_met', 'newnoun_held', 'lex_newnoun_met', 'lex_newnoun_held', 'noun_words') + LATE_POOLS + tuple('lex_' + k for k in LATE_POOLS) \
    + ('train3', 'held3', 'lex_train3', 'lex_held3') \
    + ('typical_many', 'lex_typical_many')      # E9 (free_parts), E10 (plural); appended so earlier maps keep their seeds


def strip(tok, stop):
    return [tuple(row[:row.index(stop)] if stop in row else row) for row in tok.tolist()]


def grams(m): return set((t,) for t in m) | set(zip(m, m[1:]))


def find_words(msgs, member):
    """msgs: list of tuples.  member [n_meanings, n_msgs] bool.  For each meaning: (gram, present, elsewhere)."""
    vocab = sorted(set().union(*[grams(m) for m in msgs])) if msgs else []
    if not vocab: return [(None, 0.0, 0.0)] * len(member)
    col = {g: i for i, g in enumerate(vocab)}
    G = np.zeros((len(msgs), len(vocab)), dtype=bool)
    for r, m in enumerate(msgs):
        for g in grams(m): G[r, col[g]] = True
    out = []
    for row in member:
        if row.sum() == 0: out.append((None, 0.0, 0.0)); continue
        p_in = G[row].mean(0); p_out = G[~row].mean(0) if (~row).any() else np.zeros(len(vocab))
        j = int(np.argmax(p_in - p_out - 1e-6 * np.array([len(g) for g in vocab])))     # ties: the shorter word
        out.append((vocab[j], float(p_in[j]), float(p_out[j])))
    return out


def clashes(lex, agents, pools=('typical', 'train1', 'held1'), min_n=3):
    """E7: how tangled the agents' codes are.  For each agent, each first symbol's shape (the majority over the objects
    it starts a message for, if it starts at least min_n); messages are what is spoken (`said_think` where measured,
    else `said`).  Returns shared (first symbols with a shape for more than one of `agents`), clash (of those, the ones
    whose shape differs between agents: A says X for cups, B for spoons), names (mean number of different first
    symbols per shape across agents) and many (shapes with more than one)."""
    own = {i: collections.defaultdict(collections.Counter) for i in agents}
    for p in pools:
        if p not in lex: continue
        S = lex[p].get('said_think', lex[p]['said'])
        for k, o in enumerate(lex[p]['objs']):
            for i in agents:
                m = S[i][k]
                if len(m): own[i][m[0]][o[0]] += 1
    maps = {i: {s: c.most_common(1)[0][0] for s, c in own[i].items() if sum(c.values()) >= min_n} for i in agents}
    syms = set().union(*[set(m) for m in maps.values()]) if maps else set()
    users = {s: [maps[i][s] for i in agents if s in maps[i]] for s in syms}
    shared = [s for s, u in users.items() if len(u) > 1]
    names = collections.defaultdict(set)
    for m in maps.values():
        for s, sh in m.items(): names[sh].add(s)
    return dict(shared=len(shared), clash=sum(len(set(users[s])) > 1 for s in shared),
                names=round(float(np.mean([len(v) for v in names.values()])), 3) if names else None,
                many=sum(len(v) > 1 for v in names.values()))


def spearman(a, b):
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-9))


class Battery:
    def __init__(self, wcfg, seed, device, n=512):
        self.cfg, self.device, self.n, self.seed = wcfg, device, n, seed
        self.w = World(wcfg, device, torch.Generator(device=device))
        self.A = Adults(self.w); self.STOP = self.A.STOP
        K = self.w.K; st, nd = K.status, K.ndep; S = wcfg.n_shapes
        shape = torch.arange(K.NK) // NV ** NPART
        main = shape < S - wcfg.n_late
        self.late_shape = {f'late{j}': S - wcfg.late_nouns + j for j in range(wcfg.late_nouns)}
        g = torch.Generator().manual_seed(4242)
        ids = lambda m, cap=None: (lambda k: k if cap is None or len(k) <= cap else k[torch.randperm(len(k), generator=g)[:cap]].sort().values)(m.nonzero()[:, 0])
        self.pool_ids = dict(typical=ids((st == TYP) & main), train1=ids((st == TRAIN) & (nd == 1) & main), held1=ids((st == HELD) & (nd == 1) & main))
        if wcfg.two_part > 0:
            self.pool_ids.update(train2=ids((st == TRAIN) & (nd == 2) & main, 200), held2=ids((st == HELD) & (nd == 2) & main, 200),
                                 frequent=K.frequent.clone())
        if getattr(wcfg, 'free_parts', False):                       # E9: two- and three-part kinds, trained and never met
            self.pool_ids.update(train2=ids((st == TRAIN) & (nd == 2) & main, 64), held2=ids((st == HELD) & (nd == 2) & main, 64),
                                 train3=ids((st == TRAIN) & (nd == 3) & main, 64), held3=ids((st == HELD) & (nd == 3) & main, 64))
        if wcfg.new_noun: self.pool_ids['newnoun1'] = ids((nd == 1) & ~main)
        if wcfg.new_noun and wcfg.noun_met:                               # M1c: the late noun's variants met in use, and never met
            self.pool_ids['newnoun_met'] = ids((nd == 1) & ~main & K.noun_met)
            self.pool_ids['newnoun_held'] = ids((nd == 1) & ~main & ~K.noun_met)
        for k, sh in self.late_shape.items(): self.pool_ids[k] = ids((nd == 1) & (shape == sh))
        self.prev, self.founders, self.main = {}, None, main

    def objs(self, k):
        k = torch.as_tensor(k)
        return torch.cat((self.w.K.parts_of(k), torch.zeros(len(k), 1, dtype=torch.long)), 1).to(self.device)

    def pools(self, released, noun='free'):
        """A late noun's pool is there once the noun has arrived (M1d)."""
        here = lambda k: k not in self.late_shape or isinstance(noun, str) or noun[LATE_POOLS.index(k)] != 'locked'
        P = {k: self.objs(v) for k, v in self.pool_ids.items() if here(k)}
        if getattr(self.cfg, 'plural', False) and 'typical' in P:      # E10: every noun as more than one (two)
            O = P['typical'].clone(); O[:, 4] = 1; P['typical_many'] = O
        if self.cfg.two_part > 0:
            K = self.w.K
            fresh = ((K.status == RELEASE) & (K.release_order >= released) & self.main).nonzero()[:, 0][:200]
            if len(fresh): P['fresh2'] = self.objs(fresh)
        return P

    def build(self, name, O, m, released, noun, req=REQ_KIND, **kw):
        """m episodes with every foil; targets cycle through O.  The same maps at every check."""
        key = name[4:] if name.startswith('lex_') else name
        if key in self.late_shape and not isinstance(noun, str):       # this noun's variants may appear; nouns not yet here stay away
            state = list(noun); state[LATE_POOLS.index(key)] = 'free'
        else: state = 'free' if name in NOUN_POOLS else noun
        self.w.set_state(released, state)
        k = 200 + LATER_NAMES.index(name) if name in LATER_NAMES else 1 + sorted(self.all_names).index(name)
        self.w.g.manual_seed(100003 * k + self.seed)
        T = None if O is None else O[torch.arange(m, device=self.device) % len(O)]
        return self.w.episode(m, self.cfg.dev, self.cfg.two_part, 1.0, req=torch.full((m,), req, device=self.device),
                              targets=T, all_foils=True, **kw)

    all_names = ('typical', 'train1', 'held1', 'train2', 'held2', 'frequent', 'fresh2', 'newnoun1', 'plural', 'category',
                 'category_held', 'relation', 'trainlike', 'lex_typical', 'lex_train1', 'lex_held1', 'lex_train2', 'lex_held2',
                 'lex_frequent', 'lex_fresh2', 'lex_newnoun1', 'lex_category')

    def listen(self, agents, spk, ep, who, among=None):
        """Greedy picks of the other agents (in blocks; only those in `among`, if given) for the episodes of ep.
        Returns right [B], role [B], listener [B]."""
        B = len(ep['tidx']); d = self.device
        self.own = None
        if who == 'learned': tok = agents[spk].speak(ep, greedy=True)[0]
        elif who == 'thinking': tok, self.own = self._think(spk, ep)
        elif who == 'adults': tok = self.A.messages(ep)
        else: tok = torch.full((B, self.cfg.max_len), self.STOP, dtype=torch.long, device=d)
        others = [j for j in range(len(agents)) if j != spk and (among is None or j in among)] or [j for j in range(len(agents)) if j != spk]
        owner = torch.arange(B, device=d) * len(others) // B
        pick = torch.zeros(B, dtype=torch.long, device=d)
        for m, j in enumerate(others):
            sl = owner == m
            pick[sl] = agents[j].listener(ep['lis_in'][sl], tok[sl])[0].argmax(-1)
        role = ep['roles'][torch.arange(B, device=d), pick]
        return pick == ep['tidx'], role, torch.tensor(others, device=d)[owner]

    @torch.no_grad()
    def noun_use(self, agents, P, released, think, elders, pools=None, noun='free'):
        """M1c.  For the late noun's variants (met and never met), per speaker (plain, and thinking if given):
          own_noun   share of messages with the speaker's own word for the late noun (what it says for the typical one)
          borrowed   share with its word for an OLD noun instead
          right      understood by the others on the battery's map
          right_lookalike / right_control   the same, but where the message borrowed noun X one 'other' object is
                     replaced by X with the target's departure (what the words literally name) / by an unrelated typical
                     object, and the speaker speaks again on that map
          switched   of the borrowed messages: share that use the late noun once the lookalike is there
          name       share of speakers whose message for the late noun's typical object is the adults' name for it
        A noun's word is what the speaker says for the typical object, if that is one or two symbols (and, for the
        late noun, not also its word for an old noun).  If it says three or more (a speaker that describes even the
        typical object, M1h), the word is its first symbol: the head of the phrase.  (Before 10 Dec a longer phrase
        gave no word, so own_noun and borrowed read 0 whatever was said.)
        M1d: pools = {pool: its late noun's shape}; the 'old' nouns are then every other noun that has arrived."""
        d, N, S = self.device, len(agents), self.cfg.n_shapes; proto = self.w.proto; n = self.cfg.n_obj
        if pools is None: pools = dict(newnoun_met=S - 1, newnoun_held=S - 1)
        L = self.cfg.n_late; states = [noun] * L if isinstance(noun, str) else list(noun)
        arrived = list(range(S - L)) + [S - L + j for j in range(L) if states[j] != 'locked']
        typ = torch.cat((torch.arange(S, device=d)[:, None], proto, torch.zeros(S, 1, dtype=torch.long, device=d)), 1)
        epw = self.build('noun_words', typ, S, released, 'free')
        words = [[m if 1 <= len(m) <= 2 else (m[:1] if len(m) > 2 else None) for m in strip(agents[i].speak(epw, greedy=True)[0], self.STOP)] for i in range(N)]
        g = torch.Generator().manual_seed(77 + self.seed)
        def hear(spk, ep, tok):
            B = len(tok); others = [j for j in range(N) if j != spk and j in elders] or [j for j in range(N) if j != spk]
            owner = torch.arange(B, device=d) * len(others) // B; pick = torch.zeros(B, dtype=torch.long, device=d)
            for m, j in enumerate(others):
                sl = owner == m; pick[sl] = agents[j].listener(ep['lis_in'][sl], tok[sl])[0].argmax(-1)
            return (pick == ep['tidx']).float()
        def swap(ep, slot, O):
            e = dict(ep); objs = ep['objs'].clone(); objs[torch.arange(len(slot), device=d), slot] = O
            f = self.w.features(objs); e['objs'] = objs; e['map_feats'] = f; e['lis_in'] = f
            return e
        def nouns(tok, i):
            own, X = [], []
            w = words[i][new]
            if w is not None and w in [words[i][s] for s in old]: w = None     # a word shared with an old noun is not the late noun's own
            for m in strip(tok, self.STOP):
                gm = grams(m)
                o = w is not None and tuple(w) in gm
                own.append(o); X.append(-1 if o else next((s for s in old if words[i][s] is not None and tuple(words[i][s]) in gm), -1))
            return torch.tensor(own, device=d), torch.tensor(X, device=d)
        out = {}
        for pool, new in pools.items():
            old = [s for s in arrived if s != new]; old_t = torch.tensor(old, device=d)
            where = torch.full((S,), 0, dtype=torch.long, device=d); where[old_t] = torch.arange(len(old), device=d)
            ep0 = self.build(pool, P[pool], self.n, released, noun); B = len(ep0['tidx']); r = torch.arange(B, device=d)
            T = ep0['T']; q = (T[:, 1:4] != proto[T[:, 0]]).long().argmax(1)
            pos = torch.arange(n, device=d)[None].expand(B, -1)
            free = (ep0['roles'] == R_OTHER); nt = pos != ep0['tidx'][:, None]
            slot = torch.where(free.any(1), (free.long() * (pos + 1)).argmax(1), (nt.long() * (pos + 1)).argmax(1))
            out[pool] = {}
            for who in ('learned',) + (('thinking',) if think is not None else ()):
                acc = {k: [] for k in ('own_noun', 'borrowed', 'right', 'right_lookalike', 'right_control')}; sw_n = sw_d = 0
                for i in elders:
                    say = (lambda ep: agents[i].speak(ep, greedy=True)[0]) if who == 'learned' else (lambda ep: think(i, ep)[0])
                    tok = say(ep0); own, X = nouns(tok, i); bor = X >= 0; right = hear(i, ep0, tok)
                    rl = rc = right
                    if bor.any():
                        Xc = X.clamp_min(0)
                        look = torch.cat((Xc[:, None], proto[Xc], torch.zeros(B, 1, dtype=torch.long, device=d)), 1)
                        look[r, 1 + q] = T[r, 1 + q]
                        other = old_t[(where[Xc] + 1 + torch.randint(len(old) - 1, (B,), generator=g).to(d)) % len(old)]   # another old noun
                        ctrl = torch.cat((other[:, None], proto[other], torch.zeros(B, 1, dtype=torch.long, device=d)), 1)
                        eL, eC = swap(ep0, slot, look), swap(ep0, slot, ctrl)
                        tL = say(eL); tC = say(eC)
                        rl = torch.where(bor, hear(i, eL, tL), right); rc = torch.where(bor, hear(i, eC, tC), right)
                        sw_n += int(nouns(tL, i)[0][bor].sum()); sw_d += int(bor.sum())
                    for k, v in (('own_noun', own.float()), ('borrowed', bor.float()), ('right', right), ('right_lookalike', rl), ('right_control', rc)):
                        acc[k].append(float(v.mean()))
                res = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}
                res['lookalike_drop'] = round(res['right_control'] - res['right_lookalike'], 3)
                res['switched'] = round(sw_n / sw_d, 3) if sw_d else None
                res['name'] = round(float(np.mean([words[i][new] == (new,) for i in elders])), 3)    # says the adults' name for the typical one
                out[pool][who] = res
        return out

    @staticmethod
    def _roles(role, valid):
        role = role[valid]; n = max(len(role), 1)
        c = torch.bincount(role, minlength=len(ROLE_NAMES)).tolist()
        return {ROLE_NAMES[i]: round(c[i] / n, 3) for i in range(len(ROLE_NAMES)) if c[i]}

    @torch.no_grad()
    def run(self, agents, update, released=0, noun='free', stages=None, think=None, full=False):
        cfg, N = self.cfg, len(agents); self._think = think
        was_training = [a.training for a in agents]; [a.eval() for a in agents]
        r3 = lambda x: round(float(x), 3)
        row = dict(update=update, released=released, noun=noun)
        elders = [i for i in range(N) if stages is None or stages[i] == 2] or list(range(N))     # in a life cycle: the adults
        row['adults'] = elders
        P = self.pools(released, noun)
        # ------------------------------------------------------------ what is said
        lex = {}
        for name, O in P.items():
            ep = self.build('lex_' + name, O, len(O), released, noun)
            lex[name] = dict(objs=O.tolist(), ref=strip(self.A.messages(ep), self.STOP),
                             said=[strip(agents[i].speak(ep, greedy=True)[0], self.STOP) for i in range(N)])
            if think is not None and name in THINK_POOLS:
                lex[name]['said_think'] = [strip(think(i, ep)[0], self.STOP) for i in range(N)]
        alone_think = None
        if think is not None and getattr(self.cfg, 'typical_alone', False) and 'typical' in P:
            # E6C: the typical objects in scenes where the noun alone is enough (no contrast, no other object of the shape).
            # Not a lexicon pool: the other pools, their maps and every other measure stay as before.
            self.w.set_state(released, noun); self.w.g.manual_seed(100003 * 300 + self.seed)
            O = P['typical']
            ep = self.w.episode(len(O), self.cfg.dev, self.cfg.two_part, 1.0, req=torch.full((len(O),), REQ_KIND, device=self.device),
                                targets=O, all_foils=True, no_contrast=True)
            alone_think = [strip(think(i, ep)[0], self.STOP) for i in range(N)]
        if cfg.p_category > 0:
            q = torch.arange(NPART * NV, device=self.device) // NV; v = torch.arange(NPART * NV, device=self.device) % NV
            ep = self.build('lex_category', None, NPART * NV, released, noun, req=REQ_CAT, qv=(q, v))
            lex['category'] = dict(objs=[[int(a), int(b)] for a, b in zip(q, v)], ref=strip(self.A.messages(ep), self.STOP),
                                   said=[strip(agents[i].speak(ep, greedy=True)[0], self.STOP) for i in range(N)])
        proto = self.w.K.proto.tolist()
        def departs(o): return [(q, o[1 + q]) for q in range(NPART) if o[1 + q] != proto[o[0]][q]]
        base = [k for k in ('typical', 'train1', 'train2', 'train3') if k in lex]  # where words are looked for
        base_objs = [o for k in base for o in lex[k]['objs']]
        vals = [(q, v) for q in range(NPART) for v in range(NV)]
        mem_v = np.array([[(q, v) in departs(o) for o in base_objs] for q, v in vals])
        mem_s = np.array([[o[0] == s for o in base_objs] for s in range(cfg.n_shapes)])
        meaning = torch.tensor([[o[0]] + [o[1 + q] if o[1 + q] != proto[o[0]][q] else -1 for q in range(NPART)]
                                for k in ('typical', 'train1') for o in lex[k]['objs']])      # as described: shape, and parts that depart
        iu = torch.triu_indices(len(meaning), len(meaning), 1)
        dm = (meaning[iu[0]] != meaning[iu[1]]).sum(1).float() + 1e-4 * torch.rand(iu.shape[1], generator=torch.Generator().manual_seed(0))
        def topsim(key):
            M = torch.tensor([list(m) + [self.STOP] * (cfg.max_len - len(m)) for m in key])
            return r3(spearman(dm, (M[iu[0]] != M[iu[1]]).sum(1).float() + 1e-4 * torch.rand(iu.shape[1], generator=torch.Generator().manual_seed(1))))
        row['topsim_adults'] = topsim([m for k in ('typical', 'train1') for m in lex[k]['ref']])   # what the adults' own language scores
        speaking, core = [], []
        for i in range(N):
            msgs = [m for k in base for m in lex[k]['said'][i]]
            vw = find_words(msgs, mem_v); nw = find_words(msgs, mem_s)
            okv = [w for w in vw if w[0] is not None and w[1] >= 0.8 and w[2] <= 0.2]
            okn = [w for w in nw if w[0] is not None and w[1] >= 0.8 and w[2] <= 0.2]
            sp = dict(consistency=r3(np.mean([w[1] for w in vw])), leak=r3(np.mean([w[2] for w in vw])),
                      value_words=len(okv), distinct=len({w[0] for w in okv}), nouns=len(okn),
                      words={f'{q}{v}': (None if w[0] is None else ' '.join(map(str, w[0]))) for (q, v), w in zip(vals, vw)})
            real = lambda w: w[0] if (w[0] is not None and w[1] >= 0.8 and w[2] <= 0.2) else None    # a word only if it is one
            word_of = {qv: real(w) for qv, w in zip(vals, vw)}; noun_of = [real(w) for w in nw]
            sp['own_word'], sp['exact'], sp['length'] = {}, {}, {}
            def own_hit(k, o, m):
                gm = grams(m)
                return (all(word_of[d] is not None and word_of[d] in gm for d in departs(o))
                        and (k in NOUN_POOLS or (noun_of[o[0]] is not None and noun_of[o[0]] in gm)))
            if think is not None:
                sp['own_word_think'], sp['exact_think'], sp['changed_think'] = {}, {}, {}
                for k, L in lex.items():
                    if 'said_think' not in L: continue
                    st = L['said_think'][i]
                    sp['own_word_think'][k] = r3(np.mean([own_hit(k, o, m) for o, m in zip(L['objs'], st)]))
                    sp['exact_think'][k] = r3(np.mean([a == b for a, b in zip(st, L['ref'])]))
                    sp['changed_think'][k] = r3(np.mean([a != b for a, b in zip(st, L['said'][i])]))
            for k, L in lex.items():
                said = L['said'][i]
                sp['exact'][k] = r3(np.mean([a == b for a, b in zip(said, L['ref'])]))
                sp['length'][k] = r3(np.mean([len(m) for m in said]))
                if k in ('held1', 'held2', 'fresh2', 'train1', 'train2', 'train3', 'held3') + NOUN_POOLS:
                    hit = []
                    for o, m in zip(L['objs'], said):
                        gm = grams(m)
                        hit.append(all(word_of[d] is not None and word_of[d] in gm for d in departs(o))
                                   and (k in NOUN_POOLS or (noun_of[o[0]] is not None and noun_of[o[0]] in gm)))
                    sp['own_word'][k] = r3(np.mean(hit))
            if 'category' in lex:                                                   # the same word with and without a noun
                sp['category_word'] = r3(np.mean([word_of[(q, v)] is not None and word_of[(q, v)] in grams(m)
                                                  for (q, v), m in zip(vals, lex['category']['said'][i])]))
            typ = lex['typical']['said'][i]
            sp['typical_bare'] = r3(np.mean([len(m) == 1 for m in typ]))
            if 'said_think' in lex['typical']:                                   # E6C: the bare noun in what the agents actually say
                sp['typical_bare_think'] = r3(np.mean([len(m) == 1 for m in lex['typical']['said_think'][i]]))   # (all foils: the contrast is always there)
            if alone_think is not None:                                          # E6C: typical objects with no other of their shape
                sp['alone_bare_think'] = r3(np.mean([len(m) == 1 for m in alone_think[i]]))
                sp['alone_len_think'] = r3(np.mean([len(m) for m in alone_think[i]]))
            key = [m for k in ('typical', 'train1') for m in lex[k]['said'][i]]; core.append(key)
            if i in self.prev and len(self.prev[i]) == len(key): sp['stable'] = r3(np.mean([a == b for a, b in zip(self.prev[i], key)]))
            first = {m[0] for m in key if m}; rest = {t for m in key for t in m[1:]}
            sp['class_overlap'] = r3(len(first & rest) / max(len(first | rest), 1))
            sp['topsim'] = topsim(key)
            speaking.append(sp)
        self.prev = dict(enumerate(core))
        # ------------------------------------------------------------ the community's lexicon
        pairs = [np.mean([a == b for a, b in zip(core[i], core[j])]) for i, j in itertools.combinations(elders if len(elders) > 1 else range(N), 2)]
        def modal(col): return max(set(col), key=col.count)
        modal_lex = [modal([core[i][k] for i in elders]) for k in range(len(core[0]))]
        row['community'] = dict(agreement=r3(np.mean(pairs)), agreement_min=r3(np.min(pairs)),
                                match_modal=[r3(np.mean([a == b for a, b in zip(core[i], modal_lex)])) for i in range(N)])
        if self.founders is not None and len(self.founders) == len(modal_lex):
            row['community']['retained'] = r3(np.mean([a == b for a, b in zip(self.founders, modal_lex)]))
            row['community']['match_founders'] = [r3(np.mean([a == b for a, b in zip(core[i], self.founders)])) for i in range(N)]
        self.modal_lex = modal_lex
        row['community']['clash_all'] = clashes(lex, list(range(N)))                    # E7: tangles between codes
        if len(elders) > 1: row['community']['clash_elders'] = clashes(lex, elders)
        # ------------------------------------------------------------ what is heard
        tests = [(k, self.build(k, O, self.n, released, noun)) for k, O in P.items() if k != 'frequent']
        if cfg.number > 0:
            O = P['train1'].clone(); O[:, 4] = 1
            tests.append(('plural', self.build('plural', O, self.n, released, noun)))
        if cfg.p_category > 0:
            tests.append(('category', self.build('category', None, self.n, released, noun, req=REQ_CAT)))
            tests.append(('category_held', self.build('category_held', None, self.n, released, noun, req=REQ_CAT, carrier='held')))
        if cfg.p_relation > 0: tests.append(('relation', self.build('relation', None, self.n, released, noun, req=REQ_REL)))
        self.w.set_state(released, noun); self.w.g.manual_seed(100003 * 99 + self.seed)
        trainlike = self.w.episode(self.n, cfg.dev, cfg.two_part, cfg.odd1)
        listening = []
        for i in range(N):
            L = {}
            for name, ep in tests:
                d = {}
                for who in ('learned', 'adults', 'blocked') + (('thinking',) if think is not None and name in THINK_POOLS else ()):
                    right, role, _ = self.listen(agents, i, ep, who, elders); ok = ep['valid']
                    d[who] = r3(right[ok].float().mean()) if ok.any() else None
                    if who == 'thinking' and ok.any(): d['own_thinking'] = r3(self.own[ok].float().mean())
                    if who != 'blocked':
                        rd = self._roles(role, ok); d['roles_' + who] = rd
                        tr = rd.get('target', 0.0)
                        for label, rs in (('value', ('value_foil',)), ('part', ('part_foil_a', 'part_foil_b')), ('noun', ('shape_foil',)),
                                          ('order', ('landmark',)), ('relation', ('twin',)), ('count', ('count_foil',)), ('marked', ('contrast',)), ('both', ('shares_second',))):
                            miss = sum(rd.get(x, 0.0) for x in rs)
                            if any(x in ROLE_NAMES and (ep['roles'] == ROLE_NAMES.index(x)).any() for x in rs):
                                d[f'heard_{label}_{who}'] = r3(tr / (tr + miss)) if tr + miss > 0 else None
                L[name] = d
            right, _, who_l = self.listen(agents, i, trainlike, 'learned'); blocked, _, _ = self.listen(agents, i, trainlike, 'blocked')
            L['trainlike'] = dict(learned=r3(right.float().mean()), blocked=r3(blocked.float().mean()), gain=r3(right.float().mean() - blocked.float().mean()),
                                  by_listener={int(j): r3(right[who_l == j].float().mean()) for j in who_l.unique().tolist()})
            listening.append(L)
        row['speaking'], row['listening'] = speaking, listening
        if 'newnoun_held' in P: row['noun_use'] = self.noun_use(agents, P, released, think, elders)
        late = [k for k in LATE_POOLS if k in P]
        if late:                                                        # M1d: the newest two nouns (every noun at the last check)
            row['noun_use'] = self.noun_use(agents, P, released, think, elders, noun=noun,
                                            pools={k: self.late_shape[k] for k in (late if full else late[-2:])})
        row['lexicon'] = {k: dict(objs=L['objs'], ref=L['ref'], said=L['said'], **({'said_think': L['said_think']} if 'said_think' in L else {}))
                          for k, L in lex.items()}
        # ------------------------------------------------------------ a few means for the one-line summary
        # means are over the adults (every agent in a plain community); listening tests use adult listeners
        def mean(xs):
            xs = [xs[i] for i in elders if xs[i] is not None]
            return r3(np.mean(xs)) if xs else None
        S = dict(consistency=mean([s['consistency'] for s in speaking]), value_words=mean([s['value_words'] for s in speaking]),
                 nouns=mean([s['nouns'] for s in speaking]), typical_bare=mean([s['typical_bare'] for s in speaking]), typical_bare_think=mean([s.get('typical_bare_think') for s in speaking]), alone_bare_think=mean([s.get('alone_bare_think') for s in speaking]), alone_len_think=mean([s.get('alone_len_think') for s in speaking]),
                 stable=mean([s.get('stable') for s in speaking]), agreement=row['community']['agreement'],
                 gain=mean([l['trainlike']['gain'] for l in listening]))
        for name, _ in tests:
            for who in ('learned', 'adults', 'blocked', 'thinking', 'own_thinking'):
                if who in listening[0][name]: S[f'{name}_{who}'] = mean([l[name].get(who) for l in listening])
            for k in listening[0][name]:
                if k.startswith('heard_'): S[f'{name}_{k}'] = mean([l[name].get(k) for l in listening])
        for k in speaking[0]['own_word']: S[f'own_word_{k}'] = mean([s['own_word'][k] for s in speaking])
        for key in ('own_word_think', 'exact_think', 'changed_think'):
            for k in speaking[0].get(key, {}): S[f'{key}_{k}'] = mean([s[key][k] for s in speaking])
        for k in speaking[0]['length']: S[f'length_{k}'] = mean([s['length'][k] for s in speaking])
        for k in speaking[0]['exact']: S[f'exact_{k}'] = mean([s['exact'][k] for s in speaking])
        if 'category_word' in speaking[0]: S['category_word'] = mean([s['category_word'] for s in speaking])
        for pool, D in row.get('noun_use', {}).items():
            for who, d in D.items():
                for k, v in d.items(): S[f'{pool}_{k}_{who}'] = v
        row['mean'] = S
        [a.train(t) for a, t in zip(agents, was_training)]
        return row


def summary_line(row):
    S = row['mean']; g = lambda k: '  -  ' if S.get(k) is None else f'{S[k]:.2f}'
    s = (f"u {row['update']:5d} | words: consistency {g('consistency')} value-words {g('value_words')}/15 nouns {g('nouns')} | "
         f"own-word held1 {g('own_word_held1')} | bare typical {g('typical_bare')} (thought {g('typical_bare_think')}, noun alone enough {g('alone_bare_think')}) | agree {g('agreement')} stable {g('stable')} | "
         f"train1 L/A/B {g('train1_learned')}/{g('train1_adults')}/{g('train1_blocked')} | held1 L/A/B {g('held1_learned')}/{g('held1_adults')}/{g('held1_blocked')} | "
         f"heard value {g('held1_heard_value_adults')} part {g('held1_heard_part_adults')} noun {g('held1_heard_noun_adults')} (held1, adults)")
    for k, label in (('fresh2', 'fresh2'), ('held2', 'held2'), ('newnoun1', 'new noun'), ('category', 'category'), ('category_held', 'cat held'), ('relation', 'relation'), ('plural', 'plural')):
        if S.get(f'{k}_learned') is not None: s += f" | {label} L/A {g(k + '_learned')}/{g(k + '_adults')}"
    if S.get('relation_heard_order_learned') is not None: s += f" order heard L/A {g('relation_heard_order_learned')}/{g('relation_heard_order_adults')}"
    if S.get('length_frequent') is not None: s += f" | len frequent {g('length_frequent')} vs two-part {g('length_train2')}"
    if 'retained' in row['community']: s += f" | retained {row['community']['retained']:.2f}"
    if S.get('held1_thinking') is not None:
        s += f" | THINK train1 {g('train1_thinking')} held1 {g('held1_thinking')} (own {g('held1_own_thinking')}) own-word {g('own_word_think_held1')}"
        for k in ('held2', 'fresh2', 'newnoun1', 'newnoun_met', 'newnoun_held'):
            if S.get(f'{k}_thinking') is not None: s += f" {k} {g(k + '_thinking')}"
        if S.get('train2_thinking') is not None: s += f" train2 {g('train2_thinking')}"
    for k in [k for k in LATE_POOLS if S.get(f'{k}_own_noun_learned') is not None][-1:]:
        s += f" | {k.upper()} L/A {g(k + '_learned')}/{g(k + '_adults')}"
        for who in ('learned', 'thinking'):
            if S.get(f'{k}_own_noun_{who}') is not None:
                s += f"; {who}: own-noun {g(f'{k}_own_noun_{who}')} right {g(f'{k}_right_{who}')} lookalike drop {g(f'{k}_lookalike_drop_{who}')}"
    if S.get('newnoun_held_own_noun_learned') is not None:
        for who in ('learned', 'thinking'):
            if S.get(f'newnoun_held_own_noun_{who}') is None: continue
            s += (f" | VASE {who}: never-met own-noun {g('newnoun_held_own_noun_' + who)} right {g('newnoun_held_right_' + who)}"
                  f" lookalike drop {g('newnoun_held_lookalike_drop_' + who)}; met own-noun {g('newnoun_met_own_noun_' + who)}")
    return s
