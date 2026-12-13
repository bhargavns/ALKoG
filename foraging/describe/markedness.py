"""Measures for the prototype world: do words name prototypes, and do marks name departures?

    python -m foraging.describe.markedness --run results/describe_proto/absorb_0

The keeper knows only the target, so its greedy message depends only on the kind: there are 5 typical
kinds and 60 departures (15 held out).

* Usefulness: right picks with the message, blocked, for typical and departing targets, and for
  held-out departures.
* Nouns: each shape's typical message; whether every message about the shape (typical or departing)
  holds the shape's word (the symbol or adjacent pair most specific to the shape).
* Marks: is a departure's message different from its typical message, and longer?
* Value words: for each departing value (part, value), the symbol or pair present in >= 70% of
  training departures with that value and <= 30% of other departures.
* Markedness: how often the value's word is said when the value is *typical* (on the shape whose
  prototype has it).  The prediction is rarely.
* Held-out departures: does the message hold the shape's word and the value's word?
* Departure marker: the symbol or pair most present in departures' messages and least in typical ones (a
  word for "unusual" that says neither the shape nor what departs).
* Value foils: as foils, with a third foil (same shape, same part, another value) as well: the value must be
  said.  Measured for every run, whether or not it trained with value foils.
* Foils: right picks for departing targets when both foils are on the map (another shape departing the same
  way, the same shape departing in another part), whatever the run trained on.  "Unusual" alone fails here.
"""
from collections import Counter
from pathlib import Path
import argparse, json
import numpy as np
import torch
from foraging.objects.train import play, speak
from . import analysis as A
from .env import NP, NV, N_SHAPE, PARTS, PART_NAMES, parts, part_features, N_OBJ, FEAT
from .prototype import ProtoWorld, PROTO, OWNS, HELD_DEP, HELD_KINDS, TYPICAL_KINDS, ALL_DEPARTURES, departure, describe_kind

N = 4096
TRAIN_DEPARTURES = ALL_DEPARTURES[~torch.isin(ALL_DEPARTURES, HELD_KINDS)]   # [45]


def world(conf, n, seed, dev, odd=None, value_foil=None):
    return ProtoWorld(n, dev=dev, contrast=conf['contrast'], odd=conf.get('odd', 0.0) if odd is None else odd, device=A.DEV,
                      value_foil=conf.get('value_foil', False) if value_foil is None else value_foil,
                      generator=torch.Generator(device=A.DEV).manual_seed(seed))


@torch.no_grad()
def returns(K, Fos, conf, seed=0):
    out = {}
    for name, held, controls in (('normal', 'exclude', ()), ('blocked', 'exclude', ('block',)),
                                 ('held_out', 'only', ()), ('held_out_blocked', 'only', ('block',))):
        torch.manual_seed(seed)
        w = world(conf, N, seed, conf['dev']).reset(held)
        right = play(w, K, Fos, dict(conf, symbol_cost=0.0), controls=controls)['stats']['right']
        T = parts(w.target); typical = (T == PROTO.to(A.DEV)[T[:, 0]]).all(1)
        out[name] = dict(right=round(float(right.mean()), 3))
        if held == 'exclude':
            out[name].update(typical=round(float(right[typical].mean()), 3), departing=round(float(right[~typical].mean()), 3))
    for name, controls, vf in (('foils', (), False), ('foils_blocked', ('block',), False),        # departing targets, both foils
                               ('value_foils', (), True), ('value_foils_blocked', ('block',), True)):   # ... and the value foil
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        targets = TRAIN_DEPARTURES[torch.randint(len(TRAIN_DEPARTURES), (N,), generator=g)]
        w = world(conf, N, seed, conf['dev'], odd=1.0, value_foil=vf).reset('exclude', target=targets)
        right = play(w, K, Fos, dict(conf, symbol_cost=0.0), controls=controls)['stats']['right']
        out[name] = dict(right=round(float(right.mean()), 3))
    return out


@torch.no_grad()
def message_of(K, kinds):
    k = torch.as_tensor(kinds, device=A.DEV)
    v = torch.cat((part_features(k), torch.zeros(len(k), (N_OBJ - 1) * FEAT + N_OBJ - 1, device=A.DEV)), -1)
    return A.strip(speak(K, v, greedy=True)[0])


def best_word(inside, outside):
    """The symbol or adjacent pair most present in `inside` messages and least in `outside` ones."""
    grams = set().union(*[A.ngrams(m) for m in inside]) if inside else set()
    best = None
    for g in grams:
        p_in = np.mean([g in A.ngrams(m) for m in inside]); p_out = np.mean([g in A.ngrams(m) for m in outside]) if outside else 0
        score = p_in - p_out
        if best is None or score > best[0]: best = (score, g, p_in, p_out)
    if best is None: return dict(word=None, gram=None, present=0.0, others=0.0, ok=False)
    _, g, p_in, p_out = best
    return dict(word=' '.join(map(str, g)), gram=g, present=round(float(p_in), 2), others=round(float(p_out), 2),
                ok=bool(p_in >= 0.7 and p_out <= 0.3))


def lexicon(K):
    deps = [(s, q, v) for s in range(N_SHAPE) for q in range(1, NP) for v in range(NV) if v != int(PROTO[s, q])]
    held = {(s, q, v) for s, q, v in HELD_DEP.nonzero().tolist()}
    typ = dict(zip(range(N_SHAPE), message_of(K, TYPICAL_KINDS.tolist())))
    dm = dict(zip(deps, message_of(K, [int(departure(s, q, v)) for s, q, v in deps])))
    train = [d for d in deps if d not in held]
    res = dict(typical={PARTS[0][s]: ' '.join(map(str, m)) or '(silence)' for s, m in typ.items()})
    res['departures'] = {describe_kind(int(departure(*d))): ' '.join(map(str, dm[d])) or '(silence)' for d in deps}
    # nouns: specific to a shape across its typical and departing training messages
    nouns = {}
    for s in range(N_SHAPE):
        mine = [typ[s]] + [dm[d] for d in train if d[0] == s]
        other = [typ[t] for t in range(N_SHAPE) if t != s] + [dm[d] for d in train if d[0] != s]
        nouns[s] = best_word(mine, other)
    res['nouns'] = {PARTS[0][s]: {k: v for k, v in w.items() if k != 'gram'} for s, w in nouns.items()}
    res['n_nouns'] = sum(w['ok'] for w in nouns.values())
    # marks
    res['departure_differs'] = round(float(np.mean([dm[d] != typ[d[0]] for d in train])), 3)
    res['length_typical'] = float(np.mean([len(m) for m in typ.values()]))
    res['length_departing'] = round(float(np.mean([len(dm[d]) for d in train])), 2)
    res['distinct_typical'] = len(set(typ.values()))
    res['departure_marker'] = {k: v for k, v in best_word([dm[d] for d in train], list(typ.values())).items() if k != 'gram'}
    res['distinct_departures'] = len({dm[d] for d in deps})
    # value words and markedness
    vw, marked = {}, {}
    for q in range(1, NP):
        for v in range(NV):
            mine = [dm[d] for d in train if d[1:] == (q, v)]
            other = [dm[d] for d in train if d[1:] != (q, v)]
            w = best_word(mine, other); key = f'{PART_NAMES[q]} {PARTS[q][v]}'
            vw[key] = w
            if w['gram'] is not None:
                owners = OWNS[:, q, v].nonzero()[:, 0].tolist()          # the shapes whose prototype has this value
                marked[key] = dict(said_when_departing=w['present'],
                                   said_when_typical=float(np.mean([w['gram'] in A.ngrams(typ[o]) for o in owners])))
    res['value_words'] = {k: {a: b for a, b in w.items() if a != 'gram'} for k, w in vw.items()}
    res['n_value_words'] = sum(w['ok'] for w in vw.values())
    ok = [k for k in marked if vw[k]['ok']]
    res['markedness'] = dict(per_value=marked,
                             word_said_when_departing=round(float(np.mean([marked[k]['said_when_departing'] for k in ok])), 3) if ok else None,
                             word_said_when_typical=round(float(np.mean([marked[k]['said_when_typical'] for k in ok])), 3) if ok else None)
    # held-out departures: built from the shape's word and the value's word?
    comp = []
    for s, q, v in sorted(held):
        m = A.ngrams(dm[(s, q, v)]); n, w = nouns[s], vw[f'{PART_NAMES[q]} {PARTS[q][v]}']
        comp.append(dict(kind=describe_kind(int(departure(s, q, v))), message=' '.join(map(str, dm[(s, q, v)])),
                         has_noun=bool(n['ok'] and n['gram'] in m), has_value_word=bool(w['ok'] and w['gram'] in m)))
    res['held_out'] = comp
    res['held_out_both_words'] = round(float(np.mean([c['has_noun'] and c['has_value_word'] for c in comp])), 3)
    return res


def analyse(run):
    K, Fos, conf = A.load(run)
    res = dict(config=conf, returns=returns(K, Fos, conf))
    res['language'] = None if conf.get('oracle') else lexicon(K)      # a scripted keeper has no language to measure
    (Path(run) / 'markedness.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def line(name, r):
    R, L = r['returns'], r['language']
    if L is None:
        return (f"{name:14s} right {R['normal']['right']:.2f} (typical {R['normal']['typical']:.2f}, departing {R['normal']['departing']:.2f}) "
                f"blk {R['blocked']['right']:.2f} | foils {R['foils']['right']:.2f} vs blk {R['foils_blocked']['right']:.2f} | "
                f"value foils {R['value_foils']['right']:.2f} vs blk {R['value_foils_blocked']['right']:.2f} | "
                f"held-out {R['held_out']['right']:.2f} vs blk {R['held_out_blocked']['right']:.2f} | scripted keeper")
    M = L['markedness']
    return (f"{name:14s} right {R['normal']['right']:.2f} (typical {R['normal']['typical']:.2f}, departing {R['normal']['departing']:.2f}) "
            f"blk {R['blocked']['right']:.2f} | foils {R['foils']['right']:.2f} vs blk {R['foils_blocked']['right']:.2f} | "
            f"value foils {R['value_foils']['right']:.2f} vs blk {R['value_foils_blocked']['right']:.2f} | held-out {R['held_out']['right']:.2f} vs blk {R['held_out_blocked']['right']:.2f} | "
            f"nouns {L['n_nouns']}/{N_SHAPE} (distinct typical {L['distinct_typical']}) | departure differs {L['departure_differs']:.2f}, "
            f"length typical {L['length_typical']:.1f} departing {L['length_departing']:.1f}, distinct departures {L['distinct_departures']}/{len(ALL_DEPARTURES)}, "
            f"marker {L['departure_marker']['word']} ({L['departure_marker']['present']:.2f}/{L['departure_marker']['others']:.2f}) | value words {L['n_value_words']}/15, "
            f"said departing {M['word_said_when_departing']} typical {M['word_said_when_typical']} | held-out both words {L['held_out_both_words']:.2f}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run', nargs='+', required=True)
    for run in p.parse_args().run:
        print(line(Path(run).name, analyse(run)), flush=True)
