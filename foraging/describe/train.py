"""PPO for the describe world: one keeper, M foragers (see README.md).

    python -m foraging.describe.train --output results/describe/describe_0 --seed 0
    python -m foraging.describe.train --output ... --blind          # the keeper sees only the target
    python -m foraging.describe.train --output ... --closed         # 56 kinds, Zipf, as in E2
    python -m foraging.describe.train --output ... --silent
    python -m foraging.describe.train --output ... --tail-gate      # gates measured on tail targets only
    python -m foraging.describe.train --output ... --oracle         # scripted keeper names the needed parts
    python -m foraging.describe.train --output ... --p-need 1,0,0,0 --head-share 0   # the nursery: one part, no head
    python -m foraging.describe.train --output ... --category       # requests name only the needed parts
    python -m foraging.describe.train --output ... --resume <run>/checkpoint.pt   # continue from saved weights
    python -m foraging.describe.train --output ... --category --confuse 0.5   # maps that test lumped values
    python -m foraging.describe.train --output ... --prototype absorb   # prototypes first, then departures

Episodes, gates and the PPO updates are those of the objects study (foraging/objects/train.py): the world
grows from 2 to 8 objects as the foragers master it, and the cost per symbol starts once blocking the
message lowers right picks by 0.10.
"""
from pathlib import Path
import argparse, json, time
import torch
from torch import nn
from foraging.errand.train import gae, clip_loss, norm, masked_mean
from foraging.objects.train import Gates, blocks, speak, play, replay_forager, M
from .env import World, IS_HEAD, P_NEED, request_vectors, confusion_from
from .agents import Keeper, Forager


def make_world(cfg, B, device, generator, confusion=None):
    if cfg.get('proto'):
        from .prototype import ProtoWorld
        return ProtoWorld(B, dev=cfg.get('dev_now', cfg['dev']), contrast=cfg['contrast'], odd=cfg.get('odd', 0.0), mode=cfg['mode'], device=device,
                          generator=generator, p_need=cfg['p_need'], head_share=cfg['head_share'])
    return World(B, cfg['mode'], device=device, generator=generator, blind=cfg['blind'], p_need=cfg['p_need'], category=cfg['category'],
                 head_share=cfg['head_share'], confuse=cfg.get('confuse', 0.0) if confusion is not None else 0.0, confusion=confusion)


@torch.no_grad()
def request_messages(K, device):
    """The keeper's greedy message for each of the 20 one-value requests (category keepers only)."""
    tok = speak(K, request_vectors(device), greedy=True)[0]
    from .analysis import strip
    return strip(tok)


@torch.no_grad()
def message_gain(K, Fos, cfg, n_obj, radius, seed, device, n=1024):
    """Right picks with the message minus with it blocked, on the same maps: (all targets, tail targets)."""
    out = []
    for controls in ((), ('block',)):
        w = make_world(cfg, n, device, torch.Generator(device=device).manual_seed(seed))
        right = play(w.reset('exclude', n_obj=n_obj, radius=radius), K, Fos, cfg, controls=controls)['stats']['right'].float()
        tail = ~IS_HEAD.to(device)[w.target]
        out.append((float(right.mean()), float(right[tail].mean())))
    return out[0][0] - out[1][0], out[0][1] - out[1][1]


def run(output, silent=False, blind=False, mode='open', seed=0, tail_gate=False, oracle=False, p_need=P_NEED, head_share=0.5, vocab=16, max_len=8, category=False, confuse=0.0, proto=None, dev=0.3, contrast=0.5, odd=0.0, ramp=1000, ramp_after=300, resume=None, updates=3000, B=2048, lr=3e-4, epochs=3, chunks=2,
        ent_act=0.01, ent_talk=0.01, symbol_cost=0.02, stage_max=0.06, cost_ramp=0.2, device='cuda', log=25):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    K = Keeper(vocab=vocab, max_len=max_len).to(device); Fos = [Forager().to(device) for _ in range(M)]
    done = 0
    if resume:                                                          # weights only: optimisers and gates start afresh
        ck = torch.load(resume, map_location=device)
        K.load_state_dict(ck['keeper']); [f.load_state_dict(s) for f, s in zip(Fos, ck['foragers'])]
        done = ck.get('update', ck['config']['updates'])
    torch.manual_seed(seed + done); gen = torch.Generator(device=device).manual_seed(1000 + seed + done)
    optK = torch.optim.Adam(K.parameters(), lr=lr); optF = [torch.optim.Adam(f.parameters(), lr=lr) for f in Fos]
    cfg = dict(silent=silent, blind=blind, mode=mode, symbol_cost=symbol_cost, oracle=oracle, p_need=list(p_need), category=category, confuse=confuse, proto=proto, dev=dev, contrast=contrast, odd=odd,
               head_share=head_share)
    conf = dict(cfg, seed=seed, updates=updates, B=B, lr=lr, epochs=epochs, chunks=chunks, ent_act=ent_act,
                ent_talk=ent_talk, foragers=M, stage_max=stage_max, cost_ramp=cost_ramp, tail_gate=tail_gate,
                vocab=vocab, max_len=max_len, ramp=ramp, ramp_after=ramp_after,
                resumed_from=None if resume is None else dict(checkpoint=str(resume), updates_before=done))
    (output / 'config.json').write_text(json.dumps(conf, indent=1))
    gates = Gates(symbol_cost, int(stage_max * updates), int(cost_ramp * updates))
    sl = blocks(B); curve, events = [], []; start = time.perf_counter(); gain = tail_gain = None
    confusion = None; lumps = None
    full_at = None                                                      # when the world first reached its last stage
    def departures(u):
        """Share of objects that depart from their prototype at update u ('absorb': 0, then ramped in)."""
        if proto != 'absorb': return dev
        if full_at is None or u < full_at + ramp_after: return 0.0
        return dev * min(1.0, (u - full_at - ramp_after) / max(ramp, 1))
    if confuse and not category: raise ValueError('--confuse needs --category (the confusion table is read from one-value requests)')
    for u in range(updates):
        frac = u / updates
        (n_obj, radius), cost = gates.world(), gates.cost(u)
        if proto:
            if full_at is None and gates.last_stage(): full_at = u
            dev_now = departures(u); cfg['dev_now'] = dev_now
            if proto == 'absorb' and full_at is not None and u == full_at + ramp_after:
                events.append(dict(update=u, event='departures begin', dev=dev)); print(json.dumps(events[-1]), flush=True)
        if confuse and u % log == 0:                                    # which values the keeper currently lumps
            ms = request_messages(K, device); confusion = confusion_from(ms).to(device)
            lumps = dict(distinct=len(set(ms)), lumped_pairs=int(confusion.sum()) // 2)
        w = make_world(cfg, B, device, gen, confusion).reset('exclude', n_obj=n_obj, radius=radius)
        d = play(w, K, Fos, dict(cfg, symbol_cost=cost))
        alive = d['alive'].float()
        retK = d['r'].sum(0)                                            # the keeper's one decision earns the episode's return
        nK = norm(retK - d['vK'], torch.ones_like(retK))
        advF = gae(d['r'], d['vF'], alive); retF = advF + d['vF']
        nF = torch.zeros_like(advF)
        for s in sl: nF[:, s] = norm(advF[:, s], alive[:, s])
        kt = ent_talk * max(0.1, 1 - frac)
        if proto == 'absorb' and full_at is not None and 0 <= u - full_at - ramp_after < ramp:
            kt = max(kt, 0.5 * ent_talk)                                # a little more exploration while departures arrive
        one = torch.ones(B, device=device)
        for _ in range(epochs):
            perm = [torch.arange(s.start, s.stop, device=device)[torch.randperm(s.stop - s.start, device=device)].chunk(chunks)
                    for s in sl]
            for c in range(chunks):
                pieces = [p[c] for p in perm]; idx = torch.cat(pieces)
                if silent or oracle:                                    # no keeper to train; only its value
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
        right = d['stats']['right'].float(); tail = ~IS_HEAD.to(device)[w.target]
        right_tail = float(right[tail].mean())
        new = [gates.after_update(u, right_tail if tail_gate else float(right.mean()))]
        if (u + 1) % log == 0 or u == updates - 1:
            if not silent:
                gain, tail_gain = message_gain(K, Fos, cfg, n_obj, radius, seed * 100003 + u, device)
                new.append(gates.check_cost(u, tail_gain if tail_gate else gain))
        for e in new:
            if e: events.append(e); print(json.dumps(e), flush=True)
        if (u + 1) % log == 0 or u == updates - 1:
            st = d['stats']; ret = d['r'].sum(0)
            row = dict(update=u + 1, ret=float(ret.mean()), **{k: float(v.mean()) for k, v in st.items()},
                       ret_by_forager=[round(float(ret[s].mean()), 3) for s in sl], length=float(d['lenK'].mean()),
                       objects=n_obj, radius=radius, symbol_cost=round(cost, 4),
                       right_tail=round(right_tail, 4), message_gain=None if gain is None else round(gain, 3),
                       tail_gain=None if tail_gain is None else round(tail_gain, 3),
                       seconds=round(time.perf_counter() - start, 1), **(lumps or {}),
                       **(dict(dev=round(cfg['dev_now'], 3)) if proto else {}))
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
    p.add_argument('--blind', action='store_true', help='the keeper sees only the target, not the other objects')
    p.add_argument('--closed', action='store_true', help='56 training kinds with Zipf frequencies (E2) instead of head and tail')
    p.add_argument('--seed', type=int, default=0); p.add_argument('--updates', type=int, default=3000)
    p.add_argument('--B', type=int, default=2048); p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--tail-gate', action='store_true', help='the world grows and the cost starts on tail targets only')
    p.add_argument('--oracle', action='store_true', help='diagnostic: a scripted keeper names exactly the needed parts')
    p.add_argument('--p-need', default=','.join(map(str, P_NEED)), help='probabilities that 1, 2, 3 or 4 parts are needed')
    p.add_argument('--head-share', type=float, default=0.5, help='share of requests for the 8 head kinds (0: no head)')
    p.add_argument('--category', action='store_true', help='requests name only the needed parts; the keeper knows only the request')
    p.add_argument('--confuse', type=float, default=0.0,
                   help='share of maps built around the values the keeper currently gives the same message (category only)')
    p.add_argument('--prototype', choices=('absorb', 'mixed'), default=None,
                   help='prototype world: departures ramped in after the prototypes (absorb) or present from the start (mixed)')
    p.add_argument('--dev', type=float, default=0.3, help='prototype world: share of objects that depart in one part')
    p.add_argument('--contrast', type=float, default=0.5, help='prototype world: share of maps with a same-shape contrast')
    p.add_argument('--odd', type=float, default=0.0,
                   help='prototype world: when the target departs, chance of each foil: an unusual object of another shape '
                        'departing the same way, and an unusual object of the same shape departing in another part')
    p.add_argument('--ramp', type=int, default=1000, help='absorb: updates over which departures rise to --dev')
    p.add_argument('--ramp-after', type=int, default=300, help='absorb: updates at 8 objects before departures begin')
    p.add_argument('--vocab', type=int, default=16, help='symbols the keeper may use')
    p.add_argument('--max-len', type=int, default=8, help='most symbols per message')
    p.add_argument('--symbol-cost', type=float, default=0.02)
    p.add_argument('--stage-max', type=float, default=0.06, help='longest a curriculum stage may last, as a share of training')
    p.add_argument('--cost-ramp', type=float, default=0.2, help='share of training over which the cost per symbol rises')
    p.add_argument('--resume', default=None, help='checkpoint to start from (keeper and forager weights only)')
    p.add_argument('--log', type=int, default=25)
    p.add_argument('--device', default='cuda'); p.add_argument('--threads', type=int, default=2)
    p.add_argument('--mem-fraction', type=float, default=0.5, help='cap on the share of GPU memory this process may use')
    a = p.parse_args(); torch.set_num_threads(a.threads)
    if a.device.startswith('cuda'): torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    run(a.output, a.silent, a.blind, 'closed' if a.closed else 'open', a.seed, a.tail_gate, a.oracle, tuple(float(x) for x in a.p_need.split(',')), a.head_share, a.vocab, a.max_len, a.category, a.confuse, a.prototype, a.dev, a.contrast, a.odd, a.ramp, a.ramp_after, a.resume, a.updates, a.B, a.lr,
        symbol_cost=a.symbol_cost, stage_max=a.stage_max, cost_ramp=a.cost_ramp, device=a.device, log=a.log)
