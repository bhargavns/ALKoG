"""Show how the language of a run is doing, from its logs (works while the run is going).

    python -m foraging.pick.watch results/pick/E1/B_category_s0            the last check, per agent
    python -m foraging.pick.watch results/pick/E1/B_category_s0 --history  one line per check
    python -m foraging.pick.watch RUN --say train1 --agent 0               the messages themselves
"""
from pathlib import Path
import argparse, json
from .measure import summary_line
from .world import WorldCfg, Kinds


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def show(run, history=False, say=None, agent=0, limit=40):
    run = Path(run); checks = rows(run / 'checks.jsonl'); train = [r for r in rows(run / 'train.jsonl') if 'right' in r]
    conf = json.loads((run / 'config.json').read_text())
    if train:
        t = train[-1]
        print(f"training: update {t['update']} of {conf['updates']}, {t['seconds']:.0f} s | right {t['right']:.2f}"
              + ''.join(f" {k[6:]} {t[k]:.2f}" for k in ('right_departing', 'right_category', 'right_relation') if k in t)
              + f" | length {t['length']:.2f} | adults speak {t['scripted']:.2f} | symbol cost {t['symbol_cost']}")
    if not checks: print('no check yet'); return
    if history:
        for r in checks: print(summary_line(r))
        return
    r = checks[-1]; print(summary_line(r)); N = len(r['speaking'])
    print(f"ages {r['ages']}  stages {r['stages']} (0 nursery, 1 school, 2 adult)")
    print('agent | consistency leak value-words distinct nouns | bare typical | stable | topsim | own-word ' + ' '.join(r['speaking'][0]['own_word']) + ' | match modal')
    for i, s in enumerate(r['speaking']):
        print(f"  {i}   | {s['consistency']:.2f} {s['leak']:.2f} {s['value_words']:2d}/15 {s['distinct']:2d} {s['nouns']:2d} | {s['typical_bare']:.2f} | "
              f"{s.get('stable', float('nan')):.2f} | {s['topsim']:.2f} | " + ' '.join(f"{v:.2f}" for v in s['own_word'].values())
              + f" | {r['community']['match_modal'][i]:.2f}")
    print('listening (agent as speaker; learned / adults / blocked), then where the picks go with the adults\' description')
    for name in r['listening'][0]:
        if name == 'trainlike': continue
        for i, L in enumerate(r['listening']):
            d = L[name]; f = lambda x: '  -  ' if x is None else f'{x:.2f}'
            print(f"  {name:14s} {i} | {f(d['learned'])} / {f(d['adults'])} / {f(d['blocked'])} | " + ' '.join(f'{k}:{v:.2f}' for k, v in d['roles_adults'].items()))
    if say:
        lang = rows(run / 'language.jsonl')[-1]['lexicon']
        if say not in lang: print(f'pools: {sorted(lang)}'); return
        K = Kinds(WorldCfg(**conf['world'])); L = lang[say]
        print(f'messages of agent {agent} for {say} (said | adults):')
        for o, m, ref in list(zip(L['objs'], L['said'][agent], L['ref']))[:limit]:
            what = f'part {o[0]} value {o[1]}' if say == 'category' else K.name(o)
            print(f"  {what:28s} {' '.join(map(str, m)):18s} | {' '.join(map(str, ref))}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--history', action='store_true')
    p.add_argument('--say', default=None, help='a pool: typical, train1, held1, train2, held2, fresh2, frequent, newnoun1, category')
    p.add_argument('--agent', type=int, default=0); p.add_argument('--limit', type=int, default=40)
    a = p.parse_args(); show(a.run, a.history, a.say, a.agent, a.limit)
