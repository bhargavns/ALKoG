"""Compare the finished runs of an experiment and check them against the property battery.

    python -m foraging.pick.report results/pick/E1

For each condition: the mean over seeds (lowest and highest seed in brackets) of the last check, then which
properties of notes/plan_experiments.md section 1.1 hold.  A property holds for a condition only if it holds in
every seed; with fewer than 3 seeds it is marked "(n seeds)".
"""
from collections import defaultdict
from pathlib import Path
import argparse, json
import numpy as np


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def drift(run, span=1000):
    """Share of messages (typical and one-part trained kinds) unchanged over the last `span` updates, mean over agents
    that lived through them; None if the run has no such stretch after the adults left."""
    lang = rows(Path(run) / 'language.jsonl'); conf = json.loads((Path(run) / 'config.json').read_text())
    if len(lang) < 2: return None
    last = lang[-1]; left = conf['proto_only'] + conf['ramp'] + conf['nursery_extra'] + conf['handover']
    old = [l for l in lang if l['update'] <= last['update'] - span and l['update'] >= left]
    if not old: return None
    old = old[-1]; out = []
    for i in range(len(last['ages'])):
        if last['ages'][i] - old['ages'][i] != last['update'] - old['update']: continue      # replaced in between
        a = [m for k in ('typical', 'train1') for m in old['lexicon'][k]['said'][i]]
        b = [m for k in ('typical', 'train1') for m in last['lexicon'][k]['said'][i]]
        out.append(np.mean([x == y for x, y in zip(a, b)]))
    return float(np.mean(out)) if out else None


def facts(run):
    """One dict of numbers for a finished run."""
    checks = rows(Path(run) / 'checks.jsonl')
    if not checks or not (Path(run) / 'done').exists(): return None
    r = checks[-1]; S = dict(r['mean']); S.update({k: v for k, v in r['community'].items() if not isinstance(v, list)})
    S['unchanged_1000'] = drift(run)
    born_later = [i for i, (a, st) in enumerate(zip(r['ages'], r['stages'])) if a < r['update'] and st == 2]
    S['newcomer_match'] = float(np.mean([r['community']['match_modal'][i] for i in born_later])) if born_later else None
    S['minutes'] = r['seconds'] / 60
    S.update(arrivals(run, checks))
    return S


def arrivals(run, checks):
    """M1d: each late noun's arrival test (the check at the end of its naming, before any of its variants is met):
    arrive{j}_{measure}_{speaker}; `arrive_last_*` = mean over the last two nouns; `arrive_gain_*` = that minus the
    first noun; `arrive_last_vs_held1_*` = understood on arrival / unseen variants of the founding nouns at the same
    check; `late_train1_min` = the lowest trained-kinds score from the first arrival on."""
    conf = json.loads((Path(run) / 'config.json').read_text()); k = conf['world'].get('late_nouns', 0)
    if not k: return {}
    at = [conf['new_noun_at'] + j * conf['noun_cycle'] + conf['naming_len'] for j in range(k)]
    by = {c['update']: c['mean'] for c in checks}; out = {}
    for j, u in enumerate(at):
        M = by.get(u)
        if M is None: continue
        for who in ('learned', 'thinking'):
            for m in ('own_noun', 'borrowed', 'right', 'lookalike_drop'):
                out[f'arrive{j}_{m}_{who}'] = M.get(f'late{j}_{m}_{who}')
            h = M.get(f'held1_{who}')
            out[f'arrive{j}_vs_held1_{who}'] = None if not h or M.get(f'late{j}_right_{who}') is None else M[f'late{j}_right_{who}'] / h
        out[f'arrive{j}_adults'] = M.get(f'late{j}_adults'); out[f'arrive{j}_bare_name'] = M.get(f'late{j}_name_learned')
    last = list(range(k))[-2:]
    for who in ('learned', 'thinking'):
        for m in ('own_noun', 'right', 'lookalike_drop', 'vs_held1'):
            v = [out.get(f'arrive{j}_{m}_{who}') for j in last]
            if all(x is not None for x in v):
                out[f'arrive_last_{m}_{who}'] = float(np.mean(v))
                if k > 2 and out.get(f'arrive0_{m}_{who}') is not None: out[f'arrive_gain_{m}_{who}'] = out[f'arrive_last_{m}_{who}'] - out[f'arrive0_{m}_{who}']
    v = [out.get(f'arrive{j}_adults') for j in last]
    if all(x is not None for x in v): out['arrive_last_adults'] = float(np.mean(v))
    t = [c['mean'].get('train1_learned') for c in checks if c['update'] >= conf['new_noun_at']]
    if t: out['late_train1_min'] = min(x for x in t if x is not None)
    return out


def ratio(S, a, b): return None if S.get(a) is None or not S.get(b) else S[a] / S[b]

# (label, function of the facts -> value or None, test)
PROPERTIES = [
    ('W1 words: consistency >= 0.8', lambda S: S.get('consistency'), lambda v: v >= 0.8),
    ('W1 words: values with their own word >= 13', lambda S: S.get('value_words'), lambda v: v >= 13),
    ('W2 value word heard on unseen kinds, adults speaking >= 0.8 (chance 0.5)', lambda S: S.get('held1_heard_value_adults'), lambda v: v >= 0.8),
    ('W2 value word heard on unseen kinds, agents speaking >= 0.8 (chance 0.5)', lambda S: S.get('held1_heard_value_learned'), lambda v: v >= 0.8),
    ('P1 lexicon unchanged over 1,000 updates >= 0.9', lambda S: S.get('unchanged_1000'), lambda v: v >= 0.9),
    ('P2 agreement between agents >= 0.8', lambda S: S.get('agreement'), lambda v: v >= 0.8),
    ('P3 newcomers match the community >= 0.8', lambda S: S.get('newcomer_match'), lambda v: v >= 0.8),
    ('P4 founders\' lexicon retained >= 0.8', lambda S: S.get('retained'), lambda v: v >= 0.8),
    ('G1 held-out / trained, learned speakers >= 0.8', lambda S: ratio(S, 'held1_learned', 'train1_learned'), lambda v: v >= 0.8),
    ('G1 held-out / trained, adults\' description >= 0.8', lambda S: ratio(S, 'held1_adults', 'train1_adults'), lambda v: v >= 0.8),
    ('G1 own-word composition on unseen kinds >= 0.7', lambda S: S.get('own_word_held1'), lambda v: v >= 0.7),
    ('M1b thinking: held-out / trained >= 0.8', lambda S: ratio(S, 'held1_thinking', 'train1_learned'), lambda v: v >= 0.8),
    ('M1b thinking: two-part held-out / trained >= 0.8', lambda S: ratio(S, 'held2_thinking', 'train2_learned'), lambda v: v >= 0.8),
    ('M1b thinking: own-word composition on unseen two-part kinds >= 0.7', lambda S: S.get('own_word_think_held2'), lambda v: v >= 0.7),
    ('M1b thinking: trained kinds within 0.03 of the greedy speaker', lambda S: None if S.get('train2_thinking') is None else S['train2_thinking'] - S['train2_learned'], lambda v: v >= -0.03),
    ('M1c never-met vase variants, thinking: own noun >= 0.7', lambda S: S.get('newnoun_held_own_noun_thinking'), lambda v: v >= 0.7),
    ('M1c never-met vase variants, thinking: understood / trained >= 0.8', lambda S: ratio(S, 'newnoun_held_right_thinking', 'train1_learned'), lambda v: v >= 0.8),
    ('M1c never-met vase variants, thinking: lookalike drop <= 0.05', lambda S: S.get('newnoun_held_lookalike_drop_thinking'), lambda v: v <= 0.05),
    ('M1c never-met vase variants, plain: own noun >= 0.7', lambda S: S.get('newnoun_held_own_noun_learned'), lambda v: v >= 0.7),
    ('M1d on arrival, thinking: own noun, last two nouns >= 0.7', lambda S: S.get('arrive_last_own_noun_thinking'), lambda v: v >= 0.7),
    ('M1d on arrival, thinking: own noun, last two nouns - first noun >= 0.3', lambda S: S.get('arrive_gain_own_noun_thinking'), lambda v: v >= 0.3),
    ('M1d on arrival, thinking: understood / unseen variants of founding nouns >= 0.9', lambda S: S.get('arrive_last_vs_held1_thinking'), lambda v: v >= 0.9),
    ('M1d on arrival, thinking: lookalike drop <= 0.05', lambda S: S.get('arrive_last_lookalike_drop_thinking'), lambda v: v <= 0.05),
    ('M1d trained kinds from the first arrival on >= 0.97', lambda S: S.get('late_train1_min'), lambda v: v >= 0.97),
    ('G1 two-part: first meeting / trained >= 0.8', lambda S: ratio(S, 'fresh2_learned', 'train2_learned'), lambda v: v >= 0.8),
    ('G1 two-part: held-out / trained >= 0.8', lambda S: ratio(S, 'held2_learned', 'train2_learned'), lambda v: v >= 0.8),
    ('G2 new noun: its departures / trained >= 0.8', lambda S: ratio(S, 'newnoun1_learned', 'train1_learned'), lambda v: v >= 0.8),
    ('G4 word order heard, agents speaking >= 0.8 (chance 0.5)', lambda S: S.get('relation_heard_order_learned'), lambda v: v >= 0.8),
    ('G4 relation requests right (learned) >= 0.6', lambda S: S.get('relation_learned'), lambda v: v >= 0.6),
    ('G5 typical objects get a bare noun >= 0.9', lambda S: S.get('typical_bare'), lambda v: v >= 0.9),
    ('G6 frequent kinds shorter than other two-part kinds by >= 1', lambda S: None if S.get('length_frequent') is None else S['length_train2'] - S['length_frequent'], lambda v: v >= 1.0),
    ('G8 count word heard, agents speaking >= 0.8 (chance 0.5)', lambda S: S.get('plural_heard_count_learned'), lambda v: v >= 0.8),
    ('category requests right on unseen carriers (learned) >= 0.6', lambda S: S.get('category_held_learned'), lambda v: v >= 0.6),
]
SHOW = ['train1_learned', 'train1_adults', 'train1_blocked', 'held1_learned', 'held1_adults', 'consistency', 'value_words', 'own_word_held1',
        'held1_heard_value_adults', 'held1_heard_part_adults', 'held1_heard_noun_adults', 'agreement', 'unchanged_1000', 'typical_bare',
        'train2_learned', 'fresh2_learned', 'held2_learned', 'length_frequent', 'length_train2', 'category_learned', 'category_held_learned',
        'category_word', 'relation_learned', 'relation_heard_order_learned', 'plural_learned', 'newnoun1_learned', 'train1_thinking', 'held1_thinking', 'held1_own_thinking', 'train2_thinking',
        'held2_thinking', 'held2_own_thinking', 'fresh2_thinking', 'newnoun1_thinking', 'own_word_think_held1', 'own_word_held2', 'own_word_think_held2',
        'exact_think_held2', 'changed_think_held2', 'retained', 'newcomer_match',
        'newnoun_held_learned', 'newnoun_held_thinking', 'newnoun_held_adults', 'newnoun_met_learned', 'newnoun_met_thinking'] + \
       [f'newnoun_{p}_{k}_{w}' for p in ('held', 'met') for w in ('learned', 'thinking') for k in ('own_noun', 'borrowed', 'right', 'lookalike_drop', 'switched')] + \
       [f'arrive{j}_{m}' for j in range(6) for m in ('own_noun_thinking', 'right_thinking', 'vs_held1_thinking', 'lookalike_drop_thinking', 'own_noun_learned', 'right_learned', 'adults', 'bare_name')] + \
       ['arrive_last_adults', 'late_train1_min', 'minutes']


def report(root):
    root = Path(root); by = defaultdict(dict)
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if '_s' not in d.name: continue
        c, s = d.name.rsplit('_s', 1); f = facts(d)
        if f is None: print(f'(not finished: {d.name})'); continue
        by[c][int(s)] = f
    if not by: print('no finished runs'); return {}
    out = {}
    for c, runs in by.items():
        seeds = sorted(runs); print(f'\n=== {root.name} / {c}   seeds {seeds}')
        for k in SHOW:
            v = [runs[s].get(k) for s in seeds]; v = [x for x in v if x is not None]
            if v: print(f'  {k:32s} {np.mean(v):6.2f}   [{min(v):.2f}, {max(v):.2f}]')
        verdict = {}
        for label, f, test in PROPERTIES:
            v = [f(runs[s]) for s in seeds]
            if any(x is None for x in v): continue
            ok = all(test(x) for x in v); verdict[label] = ok
            print(f"  {'HOLDS' if ok else 'fails':5s} {label}   {' '.join(f'{x:.2f}' for x in v)}" + ('' if len(seeds) >= 3 else f'   ({len(seeds)} seed{"s" if len(seeds) > 1 else ""})'))
        out[c] = dict(facts=runs, verdict=verdict)
    (root / 'report.json').write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root'); report(p.parse_args().root)
