"""PPO for the objects world: one keeper, M foragers (see README.md).

    python -m foraging.objects.train --output results/objects/speak_0 --seed 0
    python -m foraging.objects.train --output ... --silent
    python -m foraging.objects.train --output ... --symbol-cost 0
    python -m foraging.objects.train --output ... --zipf 0

Episode b belongs to forager b * M // B.  The keeper speaks once, at tick 0, and does not know which
forager it is talking to.

Gates (see Gates): the world grows in stages, from 2 objects within 2 cells of the centre (all in view
from the start) to 8 objects anywhere on the grid, each stage lasting until the foragers master it or a
time limit passes.  The cost per symbol is 0 until the world is full and the message is useful
(blocking it lowers right picks by at least `cost_gain`), then rises linearly to `symbol_cost`.
"""
from collections import deque
from pathlib import Path
import argparse, json, time
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical
from foraging.errand.train import gae, clip_loss, norm, masked_mean, silence
from .env import World, SIZE, STAT_KEYS, N_OBJ, parts
from .agents import Keeper, Forager

M = 4


STAGES = ((2, 2), (3, 3), (4, 3), (5, 4), (6, 5), (7, 5), (N_OBJ, SIZE // 2 - 1))    # (objects, placement radius)


class Gates:
    """When the world grows and when speaking starts to cost.

    Stage: advances when right picks over the last `window` updates reach chance + `margin` * (1 - chance),
    chance being 1 / objects, or after `stage_max` updates in the stage.
    Cost: 0 until the last stage is reached and blocking the message lowers right picks by `cost_gain`;
    then rises linearly to `symbol_cost` over `ramp` updates.
    """
    def __init__(self, symbol_cost, stage_max, ramp, curriculum=True, window=10, margin=0.25, cost_gain=0.10):
        self.symbol_cost, self.stage_max, self.ramp = symbol_cost, stage_max, max(ramp, 1)
        self.window, self.margin, self.cost_gain = window, margin, cost_gain
        self.stage = 0 if curriculum else len(STAGES) - 1
        self.since, self.recent, self.cost_on = 0, deque(maxlen=window), None

    def world(self): return STAGES[self.stage]

    def last_stage(self): return self.stage == len(STAGES) - 1

    def cost(self, u):
        return 0.0 if self.cost_on is None else self.symbol_cost * min(1.0, (u - self.cost_on) / self.ramp)

    def after_update(self, u, right):
        """Record this update's share of right picks; returns an event if the world grows."""
        self.recent.append(right)
        if self.last_stage(): return None
        chance = 1 / STAGES[self.stage][0]
        mastered = len(self.recent) == self.window and sum(self.recent) / self.window >= chance + self.margin * (1 - chance)
        if not mastered and u + 1 - self.since < self.stage_max: return None
        self.stage += 1; self.since = u + 1; self.recent.clear()
        return dict(update=u + 1, event='world grows', objects=STAGES[self.stage][0], radius=STAGES[self.stage][1],
                    reason='mastered' if mastered else 'time limit')

    def check_cost(self, u, gain):
        """`gain`: right picks with the message minus with it blocked.  Returns an event if the cost starts."""
        if self.cost_on is not None or self.symbol_cost == 0 or not self.last_stage() or gain < self.cost_gain: return None
        self.cost_on = u + 1
        return dict(update=u + 1, event='speaking starts to cost', message_gain=round(gain, 3))


def blocks(B):
    """Slices of the batch that belong to each forager."""
    owner = torch.arange(B) * M // B
    edges = torch.searchsorted(owner, torch.arange(M + 1)).tolist()
    return [slice(edges[m], edges[m + 1]) for m in range(M)]


def forager_vec(w, full):
    return torch.cat((w.view(full).flatten(1), F.one_hot(w.pos[:, 0], SIZE).float(), F.one_hot(w.pos[:, 1], SIZE).float(),
                      torch.full((w.B, 1), w.t / w.T, device=w.device)), -1)


def speak(K, target_vec, greedy=False, forced=None):
    """tokens, log-prob, entropy, length, value."""
    h = K.see(target_vec)
    tok, lp, ent, ln = K.mouth(h, forced=forced, greedy=greedy)
    return tok, lp, ent, ln, K.value(h).squeeze(1)


def oracle_tokens(target, spec):
    """A fixed, perfect description (diagnostic): each named part in turn, shape as 0-3, top as 4-7,
    colour as 8-11."""
    p = parts(target) + torch.tensor([0, 4, 8], device=target.device); tok = silence(len(target), target.device)
    for b in range(len(target)):
        words = p[b][spec[b]]; tok[b, :len(words)] = words
    return tok


@torch.no_grad()
def play(w, K, Fos, cfg, sample=True, controls=()):
    """Whole episodes.  controls: 'block' (foragers hear silence), 'shuffle' (another episode's message)."""
    B, T, dev = w.B, w.T, w.device
    sl = blocks(B)
    tv = w.target_features()
    if cfg['silent'] or cfg.get('oracle'):
        tok = (w.oracle_tokens() if hasattr(w, 'oracle_tokens') else oracle_tokens(w.target, w.spec)) if cfg.get('oracle') \
            else silence(B, dev)
        lpK, lenK = torch.zeros(B, device=dev), (tok != silence(1, dev)).sum(1).float()
        vK = K.value(K.see(tv)).squeeze(1)
    else:
        tok, lpK, _, lenK, vK = speak(K, tv, greedy=not sample)
    heard = tok
    if 'block' in controls: heard = silence(B, dev)
    if 'shuffle' in controls: heard = tok[torch.randperm(B, device=dev)]
    emb = torch.zeros(B, 64, device=dev)
    for m, s in enumerate(sl): emb[s] = Fos[m].ears(heard[s])
    h = torch.zeros(B, Fos[0].core, device=dev)
    keys = ('fvec', 'alive', 'act', 'lp_act', 'vF', 'r')
    rec = {k: [] for k in keys}
    for t in range(T):
        alive = ~w.done
        fvec = forager_vec(w, w.render())
        fresh = torch.full((B,), float(t == 0), device=dev)
        act = torch.zeros(B, dtype=torch.long, device=dev); lp = torch.zeros(B, device=dev); vF = torch.zeros(B, device=dev)
        for m, s in enumerate(sl):
            Fo = Fos[m]
            h[s] = Fo.step(h[s], fvec[s], emb[s], fresh[s])
            dist = Categorical(logits=Fo.policy(h[s]))
            a = dist.sample() if sample else dist.logits.argmax(-1)
            act[s] = a; lp[s] = dist.log_prob(a); vF[s] = Fo.value(torch.cat((h[s], tv[s]), -1)).squeeze(1)
        r = w.step(act)
        if t == 0: r = r - cfg['symbol_cost'] * lenK          # the cost of speaking falls on the whole team
        for k, v in (('fvec', fvec), ('alive', alive), ('act', act), ('lp_act', lp), ('vF', vF), ('r', r)):
            rec[k].append(v)
    out = {k: torch.stack(v) for k, v in rec.items()}
    out.update(tok=tok, heard=heard, lpK=lpK, lenK=lenK, vK=vK, target_vec=tv)
    out['stats'] = {k: v.clone() for k, v in w.stats.items()}
    return out


def replay_forager(Fo, d, idx):
    T = d['r'].shape[0]; B = len(idx)
    fvec = d['fvec'][:, idx]; emb = Fo.ears(d['heard'][idx]); tv = d['target_vec'][idx]
    seeF = Fo.encode(fvec.reshape(T * B, -1), emb.repeat(T, 1)).view(T, B, -1)          # rows are tick-major
    h = torch.zeros(B, Fo.core, device=fvec.device); hs = []
    for t in range(T):
        fresh = torch.full((B, 1), float(t == 0), device=fvec.device)
        h = Fo.memory(torch.cat((seeF[t], emb, fresh), -1), h); hs.append(h)
    h = torch.stack(hs)
    dist = Categorical(logits=Fo.policy(h))
    return dict(lp_act=dist.log_prob(d['act'][:, idx]), ent_act=dist.entropy(),
                vF=Fo.value(torch.cat((h, tv[None].expand(T, -1, -1)), -1)).squeeze(-1))


@torch.no_grad()
def message_gain(K, Fos, cfg, n_obj, radius, seed, device, n=1024):
    """Right picks with the message minus with it blocked, on the same maps."""
    out = []
    for controls in ((), ('block',)):
        w = World(n, cfg['zipf'], device=device, generator=torch.Generator(device=device).manual_seed(seed),
                  p_parts=cfg['p_parts'], freq_mode=cfg['freq_mode'])
        out.append(float(play(w.reset('exclude', n_obj=n_obj, radius=radius), K, Fos, cfg, controls=controls)['stats']['right'].mean()))
    return out[0] - out[1]


def requests(cfg, n, device, generator):
    """[n, 15] keeper inputs drawn as in training (target from the frequencies, named parts from p_parts)."""
    w = World(n, cfg['zipf'], device=device, generator=generator, p_parts=cfg['p_parts'], freq_mode=cfg['freq_mode'])
    return w.reset('exclude', n_obj=2, radius=2).target_features()


def imitate(old, cfg, steps, lr, device, generator, bottleneck):
    """A fresh keeper learns the old keeper's greedy messages.

    bottleneck > 0: from a fixed set of that many requests (drawn as in training, so common requests are
    likely to be in it and rare ones not); the new keeper must generalise to the rest.
    bottleneck = 0: from 512 fresh requests at every step (no bottleneck).
    Returns the new keeper, the share of the fixed set it reproduces exactly, and the share of 2,048 fresh
    requests on which it says exactly what the old keeper says.
    """
    new = Keeper(vocab=old.vocab, max_len=old.max_len).to(device); opt = torch.optim.Adam(new.parameters(), lr=lr)
    fixed = requests(cfg, bottleneck, device, generator) if bottleneck else None
    with torch.no_grad(): fixed_tok = speak(old, fixed, greedy=True)[0] if bottleneck else None
    for _ in range(steps):
        x = fixed if bottleneck else requests(cfg, 512, device, generator)
        with torch.no_grad(): target = fixed_tok if bottleneck else speak(old, x, greedy=True)[0]
        lp = speak(new, x, forced=target)[1]
        loss = -lp.mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(new.parameters(), 1.0); opt.step()
    with torch.no_grad():
        learned = float((speak(new, fixed, greedy=True)[0] == fixed_tok).all(1).float().mean()) if bottleneck else None
        x = requests(cfg, 2048, device, generator)
        same = float((speak(new, x, greedy=True)[0] == speak(old, x, greedy=True)[0]).all(1).float().mean())
    return new, learned, same


def run(output, silent=False, seed=0, updates=3000, B=2048, lr=3e-4, epochs=3, chunks=2, ent_act=0.01, ent_talk=0.01,
        symbol_cost=0.02, zipf=1.0, p_parts=(0.0, 0.0, 1.0), freq_mode='kinds', oracle=False, curriculum=True, stage_max=0.06, cost_ramp=0.2, generation=0, generation_start=1 / 3, bottleneck=32, imitation_steps=300, vocab=16, max_len=8, device='cuda', log=25):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); gen = torch.Generator(device=device).manual_seed(1000 + seed)
    K = Keeper(vocab=vocab, max_len=max_len).to(device); Fos = [Forager().to(device) for _ in range(M)]
    optK = torch.optim.Adam(K.parameters(), lr=lr); optF = [torch.optim.Adam(f.parameters(), lr=lr) for f in Fos]
    cfg = dict(silent=silent, symbol_cost=symbol_cost, zipf=zipf, oracle=oracle, p_parts=list(p_parts), freq_mode=freq_mode)
    conf = dict(cfg, seed=seed, updates=updates, B=B, lr=lr, epochs=epochs, chunks=chunks, ent_act=ent_act,
                ent_talk=ent_talk, foragers=M, curriculum=curriculum, stage_max=stage_max, cost_ramp=cost_ramp,
                generation=generation, generation_start=generation_start, bottleneck=bottleneck, imitation_steps=imitation_steps,
                vocab=vocab, max_len=max_len)
    (output / 'config.json').write_text(json.dumps(conf, indent=1))
    gates = Gates(symbol_cost, int(stage_max * updates), int(cost_ramp * updates), curriculum)
    sl = blocks(B); curve, events = [], []; start = time.perf_counter(); gain = None
    for u in range(updates):
        frac = u / updates
        start_gen = int(generation_start * updates)
        if generation and not silent and not oracle and u >= start_gen and u > 0 and (u - start_gen) % generation == 0:
            K, learned, same = imitate(K, cfg, imitation_steps, 1e-3, device, gen, bottleneck)
            optK = torch.optim.Adam(K.parameters(), lr=lr)
            events.append(dict(update=u, event='new keeper', learned_bottleneck=None if learned is None else round(learned, 3),
                               same_on_fresh_requests=round(same, 3)))
            print(json.dumps(events[-1]), flush=True)
        (n_obj, radius), cost = gates.world(), gates.cost(u)
        w = World(B, zipf, device=device, generator=gen, p_parts=p_parts, freq_mode=freq_mode).reset('exclude', n_obj=n_obj, radius=radius)
        d = play(w, K, Fos, dict(cfg, symbol_cost=cost))
        alive = d['alive'].float()
        retK = d['r'].sum(0)                                            # the keeper's one decision earns the episode's return
        nK = norm(retK - d['vK'], torch.ones_like(retK))
        advF = gae(d['r'], d['vF'], alive); retF = advF + d['vF']
        nF = torch.zeros_like(advF)
        for s in sl: nF[:, s] = norm(advF[:, s], alive[:, s])
        kt = ent_talk * max(0.1, 1 - frac)
        one = torch.ones(B, device=device)
        for _ in range(epochs):
            parts = [torch.arange(s.start, s.stop, device=device)[torch.randperm(s.stop - s.start, device=device)].chunk(chunks)
                     for s in sl]
            for c in range(chunks):
                pieces = [p[c] for p in parts]; idx = torch.cat(pieces)
                if silent or oracle:                                   # no keeper to train; only its value
                    vK = K.value(K.see(d['target_vec'][idx])).squeeze(1)
                    loss = 0.5 * ((vK - retK[idx]) ** 2).mean()
                else:
                    _, lp, ent, _, vK = speak(K, d['target_vec'][idx], forced=d['tok'][idx])
                    loss = clip_loss(lp, d['lpK'][idx], nK[idx], one[idx]) - kt * ent.mean() + 0.5 * ((vK - retK[idx]) ** 2).mean()
                for m, ix in enumerate(pieces):
                    of = replay_forager(Fos[m], d, ix); am = alive[:, ix]
                    loss = loss + clip_loss(of['lp_act'], d['lp_act'][:, ix], nF[:, ix], am) \
                        - ent_act * masked_mean(of['ent_act'], am) + 0.5 * masked_mean((of['vF'] - retF[:, ix]) ** 2, am)
                optK.zero_grad(); [o.zero_grad() for o in optF]
                loss.backward()
                nn.utils.clip_grad_norm_(K.parameters(), 0.5); [nn.utils.clip_grad_norm_(f.parameters(), 0.5) for f in Fos]
                optK.step(); [o.step() for o in optF]
        new = [gates.after_update(u, float(d['stats']['right'].mean()))]
        if (u + 1) % log == 0 or u == updates - 1:
            if not silent:
                gain = message_gain(K, Fos, cfg, n_obj, radius, seed * 100003 + u, device)
                new.append(gates.check_cost(u, gain))
        for e in new:
            if e: events.append(e); print(json.dumps(e), flush=True)
        if (u + 1) % log == 0 or u == updates - 1:
            st = d['stats']; ret = d['r'].sum(0)
            row = dict(update=u + 1, ret=float(ret.mean()), **{k: float(v.mean()) for k, v in st.items()},
                       ret_by_forager=[round(float(ret[s].mean()), 3) for s in sl], length=float(d['lenK'].mean()),
                       objects=n_obj, radius=radius, symbol_cost=round(cost, 4),
                       message_gain=None if gain is None else round(gain, 3),
                       seconds=round(time.perf_counter() - start, 1))
            curve.append(row); print(json.dumps(row), flush=True)
            torch.save(dict(keeper=K.state_dict(), foragers=[f.state_dict() for f in Fos], config=conf, update=u + 1),
                       output / 'checkpoint_partial.pt')
    torch.save(dict(keeper=K.state_dict(), foragers=[f.state_dict() for f in Fos], config=conf), output / 'checkpoint.pt')
    (output / 'curve.json').write_text(json.dumps(curve))
    (output / 'events.json').write_text(json.dumps(events, indent=1))
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True); p.add_argument('--silent', action='store_true')
    p.add_argument('--seed', type=int, default=0); p.add_argument('--updates', type=int, default=3000)
    p.add_argument('--B', type=int, default=2048); p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--symbol-cost', type=float, default=0.02); p.add_argument('--zipf', type=float, default=1.0)
    p.add_argument('--no-curriculum', action='store_true', help='full world from the start')
    p.add_argument('--stage-max', type=float, default=0.06, help='longest a curriculum stage may last, as a share of training')
    p.add_argument('--cost-ramp', type=float, default=0.2, help='share of training over which the cost per symbol rises')
    p.add_argument('--frequency', default='kinds', choices=('kinds', 'parts'),
                   help="Zipf over whole kinds, or over each part's values independently")
    p.add_argument('--parts', default='0,0,1', help='probabilities that a request names 1, 2 or 3 parts')
    p.add_argument('--generation', type=int, default=0, help='a new keeper every N updates (0 = never)')
    p.add_argument('--generation-start', type=float, default=1 / 3, help='share of training before the first new keeper')
    p.add_argument('--bottleneck', type=int, default=32, help='requests a new keeper learns from (0 = fresh ones, no bottleneck)')
    p.add_argument('--imitation-steps', type=int, default=300)
    p.add_argument('--vocab', type=int, default=16, help="symbols the keeper may use (at most 16)")
    p.add_argument('--max-len', type=int, default=8, help='longest utterance (at most 8)')
    p.add_argument('--oracle', action='store_true', help='diagnostic: the foragers hear a fixed perfect description')
    p.add_argument('--log', type=int, default=25)
    p.add_argument('--device', default='cuda'); p.add_argument('--threads', type=int, default=2)
    p.add_argument('--mem-fraction', type=float, default=0.5, help='cap on the share of GPU memory this process may use')
    a = p.parse_args(); torch.set_num_threads(a.threads)
    if a.device.startswith('cuda'): torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    run(a.output, a.silent, a.seed, a.updates, a.B, a.lr, symbol_cost=a.symbol_cost, zipf=a.zipf, p_parts=tuple(float(x) for x in a.parts.split(',')), freq_mode=a.frequency, oracle=a.oracle,
        curriculum=not a.no_curriculum, generation=a.generation,
        generation_start=a.generation_start, bottleneck=a.bottleneck, imitation_steps=a.imitation_steps, vocab=a.vocab, max_len=a.max_len, stage_max=a.stage_max, cost_ramp=a.cost_ramp, device=a.device, log=a.log)
