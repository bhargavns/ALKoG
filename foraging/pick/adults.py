"""The scripted adults: what they say for each request, and a rule-based reading of it (for tests).

Grammar 'part_value' (S shapes):  noun = shape;  a departing part = part word (S + q) then value word
(S + 3 + v), parts in the order top, colour, pattern;  count word after the description when there are two or
three;  relation: description of X, REL, description of Y.  Grammar 'value': one word per value
(S + 5 q + v) in place of the part word and value word.  STOP = vocab.

* Kind request, full:      noun + every departing part (+ count word).
* Kind request, minimal (the speaker sees the map; cfg.sees_map): the shortest of
      noun                 if the target is typical, or no other object has its shape;
      modifier alone       (one-part target) if no other object has that value in that part;
      noun + one modifier  (two-part target) if that already singles it out among its shape;
      the full description otherwise.
* Category request:        the modifier alone.
* Relation request:        full descriptions of X and Y around REL.

How a message is read (interpret): keep the objects that fit every word said; among them take the least marked
(fewest departures, one before many).  A bare noun therefore means the typical one if it is there.

Holistic adults (emergence runs): a random 3-symbol name per kind and per category value, with no shared
parts.
"""
import torch
from .world import NV, NPART, NCOUNT, REQ_KIND, REQ_CAT, REQ_REL, kind_id, NOUN_GRAMMARS


class Adults:
    def __init__(self, world, kind='grammar', seed=0):
        self.w, self.cfg, self.kind = world, world.cfg, kind
        self.W = world.cfg.words(); self.vocab = world.cfg.n_vocab(); self.STOP = self.vocab; self.L = world.cfg.max_len
        if kind == 'holistic':
            if self.cfg.p_relation > 0 or self.cfg.number > 0: raise ValueError('holistic adults: no relations or number')
            n = world.K.NK + NPART * NV
            g = torch.Generator().manual_seed(9000 + seed)
            if self.vocab ** 3 < n: raise ValueError('vocabulary too small for holistic names')
            codes = torch.randperm(self.vocab ** 3, generator=g)[:n]
            self.table = torch.stack((codes // self.vocab ** 2, codes // self.vocab % self.vocab, codes % self.vocab), 1).to(world.device)
        elif kind != 'grammar': raise ValueError(kind)

    # ------------------------------------------------------------------ speaking
    def _compact(self, cols):
        """cols: list of [B] token tensors with -1 where nothing is said -> [B, L] left-packed, STOP-padded."""
        M = torch.stack(cols, 1); B, K = M.shape
        key = (M < 0).long() * K + torch.arange(K, device=M.device)[None]
        M = M.gather(1, key.argsort(1))
        M = torch.where(M < 0, torch.full_like(M, self.STOP), M)
        if K < self.L: M = torch.cat((M, torch.full((B, self.L - K), self.STOP, dtype=torch.long, device=M.device)), 1)
        if K > self.L:
            if (M[:, self.L:] != self.STOP).any(): raise ValueError('an adult message is longer than max_len')
            M = M[:, :self.L]
        return M

    def _cols(self, O, say_noun, say_part, say_count=True):
        """Token columns for describing objects O [B, 5]: noun if say_noun [B], part q if say_part [B, 3]."""
        W = self.W; none = torch.full((len(O),), -1, dtype=torch.long, device=O.device)
        cols = [torch.where(say_noun, O[:, 0], none)]
        for q in range(NPART):
            if W['part'] is not None:
                cols.append(torch.where(say_part[:, q], torch.full_like(none, W['part'] + q), none))
                cols.append(torch.where(say_part[:, q], W['value'] + O[:, 1 + q], none))
            else: cols.append(torch.where(say_part[:, q], W['value'] + NV * q + O[:, 1 + q], none))
        if say_count: cols.append(torch.where(O[:, 4] > 0, W['count'] + O[:, 4] - 1, none))
        return cols

    def describe(self, O):
        """The full description of objects O [B, 5]."""
        dq = O[:, 1:4] != self.w.proto[O[:, 0]]
        return self._compact(self._cols(O, torch.ones(len(O), dtype=torch.bool, device=O.device), dq))

    def kind_message(self, ep, minimal=None):
        T, objs = ep['T'], ep.get('spk_objs', ep['objs']); B = len(T); r = torch.arange(B, device=T.device)   # the map the speaker sees
        dq = T[:, 1:4] != self.w.proto[T[:, 0]]; nd = dq.sum(1)
        yes = torch.ones(B, dtype=torch.bool, device=T.device)
        if not (self.cfg.sees_map if minimal is None else minimal):
            return self._compact(self._cols(T, yes, dq))
        q1 = dq.long().argmax(1); q2 = NPART - 1 - dq.flip(1).long().argmax(1)
        same = objs[:, :, 0] == T[:, 0, None]; alone = same.sum(1) == 1
        has1 = objs[r[:, None], :, (1 + q1)[:, None]].squeeze(1) == T[r, 1 + q1][:, None]       # [B, n] same value in part q1
        has2 = objs[r[:, None], :, (1 + q2)[:, None]].squeeze(1) == T[r, 1 + q2][:, None]
        only_noun = (nd == 0) | alone
        mod_alone = (nd == 1) & ~alone & (has1.sum(1) == 1)
        u1 = (nd == 2) & ~alone & ((same & has1).sum(1) == 1)
        u2 = (nd == 2) & ~alone & ~u1 & ((same & has2).sum(1) == 1)
        say_noun = ~mod_alone
        say = dq & ~only_noun[:, None]
        e = torch.nn.functional.one_hot
        say = torch.where(u1[:, None], e(q1, NPART).bool(), say)
        say = torch.where(u2[:, None], e(q2, NPART).bool(), say)
        return self._compact(self._cols(T, say_noun, say))

    def category_message(self, ep):
        B = len(ep['T']); d = ep['T'].device
        O = torch.zeros(B, 5, dtype=torch.long, device=d); r = torch.arange(B, device=d)
        O[r, 1 + ep['cq']] = ep['cv']
        say = torch.nn.functional.one_hot(ep['cq'], NPART).bool()
        return self._compact(self._cols(O, torch.zeros(B, dtype=torch.bool, device=d), say, say_count=False))

    def relation_message(self, ep):
        X, Y = ep['T'], ep['land']; m = ep['req'] == REQ_REL                  # other episodes get an empty message here
        dx = (X[:, 1:4] != self.w.proto[X[:, 0]]) & m[:, None]; dy = (Y[:, 1:4] != self.w.proto[Y[:, 0]]) & m[:, None]
        rel = torch.where(m, self.W['rel'], -1)
        return self._compact(self._cols(X, m, dx, False) + [rel] + self._cols(Y, m, dy, False))

    def noun_message(self, ep):
        """E10/E11: the noun's stem for one; its plural form for more than one (arapaho.py: stem + ending; english.py:
        stem + -s / -es, its own word (men), or the stem again (sheep))."""
        from .world import noun_grammar
        G = noun_grammar(self.cfg.grammar); T = ep['T']
        F = torch.full((G.N_NOUNS, 2), -1, dtype=torch.long, device=T.device)
        for s_, f in enumerate(G.PLURAL_FORMS): F[s_, :len(f)] = torch.tensor(f)
        many = T[:, 4] > 0; pf = F[T[:, 0]]
        cols = [torch.where(many, pf[:, 0], T[:, 0]), torch.where(many, pf[:, 1], torch.full_like(T[:, 0], -1))]
        return self._compact(cols)

    def messages(self, ep):
        """[B, L] what the adults say for every episode of a batch."""
        req = ep['req']
        if self.cfg.grammar in NOUN_GRAMMARS and self.kind == 'grammar': return self.noun_message(ep)
        if self.kind == 'holistic':
            idx = torch.where(req == REQ_CAT, self.w.K.NK + NV * ep['cq'] + ep['cv'], kind_id(ep['T']))
            tok = torch.full((len(req), self.L), self.STOP, dtype=torch.long, device=req.device)
            tok[:, :3] = self.table[idx]
            return tok
        tok = self.kind_message(ep)
        if (req == REQ_CAT).any(): tok = torch.where((req == REQ_CAT)[:, None], self.category_message(ep), tok)
        if (req == REQ_REL).any(): tok = torch.where((req == REQ_REL)[:, None], self.relation_message(ep), tok)
        return tok

    # ------------------------------------------------------------------ reading (tests and scripted listeners)
    def _parse(self, words):
        """A description -> (shape or None, {part: value}, count or None), or None if it is not one."""
        W, S = self.W, self.cfg.n_shapes
        if self.cfg.grammar in NOUN_GRAMMARS:                        # E10/E11: a stem (one) or a noun's plural form
            from .world import noun_grammar
            G = noun_grammar(self.cfg.grammar); w = tuple(words)
            many = [s_ for s_, f in enumerate(G.PLURAL_FORMS) if f == w]
            one = [w[0]] if len(w) == 1 and w[0] < S else []
            if one and many: return one[0], {}, None                 # sheep: either number (the least marked wins)
            if one: return one[0], {}, 0
            if many: return many[0], {}, 'many'
            return None
        shape, parts, count, i = None, {}, None, 0
        if i < len(words) and words[i] < S: shape = words[i]; i += 1
        while i < len(words):
            t = words[i]
            if W['part'] is not None and W['part'] <= t < W['part'] + NPART:
                if i + 1 >= len(words) or not (W['value'] <= words[i + 1] < W['value'] + NV): return None
                q = t - W['part']
                if q in parts: return None
                parts[q] = words[i + 1] - W['value']; i += 2
            elif W['part'] is None and W['value'] <= t < W['value'] + NPART * NV:
                q, v = divmod(t - W['value'], NV)
                if q in parts: return None
                parts[q] = v; i += 1
            elif W['count'] <= t < W['count'] + NCOUNT - 1 and i == len(words) - 1: count = t - W['count'] + 1; i += 1
            else: return None
        return shape, parts, count

    def interpret(self, tok, ep):
        """For each episode, the slot the message picks out, or -1 if it picks none or more than one."""
        proto = self.w.proto.tolist(); out = []
        n = ep['objs'].shape[1]
        for b in range(len(tok)):
            words = [t for t in tok[b].tolist() if t != self.STOP]
            objs = ep['objs'][b].tolist()
            marked = [sum(o[1 + q] != proto[o[0]][q] for q in range(NPART)) + (o[4] > 0) for o in objs]
            def fits(o, d):
                shape, parts, count = d
                if count == 'many': return o[0] == shape and o[4] > 0         # E10: the plural ending, any number above one
                return (shape is None or o[0] == shape) and all(o[1 + q] == v for q, v in parts.items()) and (count is None or o[4] == count)
            def exact(o, d):                                           # the kind the description names, nothing more
                shape, parts, count = d
                return shape == o[0] and all(o[1 + q] == parts.get(q, proto[o[0]][q]) for q in range(NPART)) and o[4] == (count or 0)
            if self.W['rel'] in words:
                k = words.index(self.W['rel']); dx, dy = self._parse(words[:k]), self._parse(words[k + 1:])
                if dx is None or dy is None or dx[0] is None or dy[0] is None: out.append(-1); continue
                c = [i for i in range(n) if exact(objs[i], dx) and (exact(objs[i - 1], dy) or exact(objs[(i + 1) % n], dy))]
            else:
                d = self._parse(words)
                if d is None or not words: out.append(-1); continue
                c = [i for i in range(n) if fits(objs[i], d)]
                if c: lo = min(marked[i] for i in c); c = [i for i in c if marked[i] == lo]
            out.append(c[0] if len(c) == 1 else -1)
        return torch.tensor(out, device=tok.device)
