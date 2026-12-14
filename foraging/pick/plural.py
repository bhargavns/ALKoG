"""E10 / E11 readout: number marking on Arapaho or English nouns (the run's world.grammar), from a run's language.jsonl (what every agent says at every check).

    python -m foraging.pick.plural results/pick/E10/arapaho_s0            (one line per check, then the last in detail)

Per check, over the agents past their nursery (all agents if none is):
  marked     share of nouns whose phrase for more than one differs from the phrase for one
  ending     share of nouns (wug nouns left out) whose phrase for more than one carries the noun's own taught
             plural symbols (an Arapaho ending; an English -s / -es or irregular word); sheep counts if it adds none
  adult      share of phrases (one and more than one) identical to the adults'
  agree      share of agent pairs saying the identical phrase, over both numbers
  wug        the ending each wug noun gets (the symbol added for more than one), with how many agents use it
  drift      nouns whose community ending (modal) is not their own, frequent and rare nouns separately
"""
import collections, itertools, json, sys
from pathlib import Path
from .world import noun_grammar

_G = noun_grammar('arapaho')                                  # set by use(): the run's noun grammar (E10 arapaho, E11 english)


def use(grammar):
    global _G
    _G = noun_grammar(grammar)
    return _G


def phrases(row, pool):
    L = row['lexicon'][pool]
    return L.get('said_think', L['said']), L['ref'], [o[0] for o in L['objs']]


def ending_of(one, many):
    """The ending symbols in the phrase for more than one that the phrase for one lacks (None if there are none).
    14 Dec: no longer assumes the phrase for one is a prefix of it: at 1,100 agents said "woman rock" for one woman and
    "woman -no" for several, which the prefix rule read as no ending at all."""
    E = _G.N_NOUNS; one = tuple(one)
    e = tuple(t for t in many if t >= E and t not in one)
    return e or None


def singular_extra(one, s):
    """What the phrase for one says besides the noun's own stem (None if just the stem)."""
    e = tuple(t for t in one if t != s)
    return e or None


def check(row, nursery=900, S_end=None):
    said1, ref1, sh1 = phrases(row, 'typical'); saidm, refm, shm = phrases(row, 'typical_many')
    assert sh1 == shm
    ages = row['ages']; who = [i for i, a in enumerate(ages) if a >= nursery] or list(range(len(ages)))
    E = _G.N_NOUNS; end_sym = lambda s: tuple(t for t in _G.PLURAL_FORMS[s] if t >= E) or None   # the taught plural's extra symbols
    WUG, WEIGHTS = _G.WUG, _G.WEIGHTS
    phr1, phrm = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    marked, own, adult, ends = [], [], [], collections.defaultdict(collections.Counter)
    sing = collections.defaultdict(collections.Counter)
    for i in who:
        for k, s in enumerate(sh1):
            one, many = tuple(said1[i][k]), tuple(saidm[i][k])
            marked.append(one != many); adult += [one == tuple(ref1[k]), many == tuple(refm[k])]
            e = ending_of(one, many); ends[s][e] += 1; sing[s][singular_extra(one, s)] += 1; phr1[s][one] += 1; phrm[s][many] += 1
            if s not in WUG: own.append(e == end_sym(s))
    pairs = [all(tuple(said1[i][k]) == tuple(said1[j][k]) and tuple(saidm[i][k]) == tuple(saidm[j][k]) for k in [k_]) for i, j in itertools.combinations(who, 2) for k_ in range(len(sh1))]
    m = lambda xs: round(sum(xs) / max(len(xs), 1), 3)
    modal = {s: c.most_common(1)[0] for s, c in ends.items()}
    drift = {'frequent': [], 'rare': []}
    for s, (e, n) in modal.items():
        if s in WUG: continue
        if e != end_sym(s): drift['frequent' if WEIGHTS[s] > 1 else 'rare'].append(s)
    return dict(update=row['update'], ages=ages, marked=m(marked), ending=m(own), adult=m(adult), agree=m(pairs),
                wug={s: modal.get(s) for s in WUG}, drift=drift, modal=modal, n_agents=len(who),
                singular={s: c.most_common(1)[0] for s, c in sing.items()},
                phrase_one={s: c.most_common(1)[0] for s, c in phr1.items()}, phrase_many={s: c.most_common(1)[0] for s, c in phrm.items()})


def main(run):
    cfg = json.load(open(Path(run) / 'config.json'))
    G = use(cfg['world']['grammar']); NOUNS, WUG, WEIGHTS = G.NOUNS, G.WUG, G.WEIGHTS
    rows = [json.loads(l) for l in open(Path(run) / 'language.jsonl')]
    names = G.symbol_names(64); show = lambda e: 'none' if not e else '+'.join(names[t] for t in e)
    phrase = lambda e: ' '.join(names[t] for t in e) if e else '(nothing)'
    for r in rows:
        if 'typical_many' not in r['lexicon']: continue
        c = check(r)
        wug = ', '.join(f"{NOUNS[s][1]} {show(v[0]) if v else '?'} ({v[1] if v else 0}/{c['n_agents']})" for s, v in c['wug'].items())
        print(f"u {c['update']:5d}  marked {c['marked']:.2f}  own plural {c['ending']:.2f}  adult form {c['adult']:.2f}  agree {c['agree']:.2f}"
              f"  | wug: {wug}  | drifted: frequent {[NOUNS[s][1] for s in c['drift']['frequent']]} rare {[NOUNS[s][1] for s in c['drift']['rare']]}", flush=True)
    if rows and 'typical_many' in rows[-1]['lexicon']:
        c = check(rows[-1])
        print('\nlast check, per noun: taught plural -> the community phrases for one and for more than one (agents):')
        for s in sorted(c['modal']):
            p1, n1 = c['phrase_one'][s]; pm, nm = c['phrase_many'][s]
            print(f"  {NOUNS[s][1]:9s} taught {NOUNS[s][3]:10s} | one: {phrase(p1):24s} ({n1}/{c['n_agents']})  more: {phrase(pm):24s} ({nm}/{c['n_agents']})"
                  f"{'  (wug)' if s in WUG else ''}{'  (frequent)' if WEIGHTS[s] > 1 else ''}")


if __name__ == '__main__':
    main(sys.argv[1])
