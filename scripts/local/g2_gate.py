"""10 Dec: start G2 only if G1Q top_nocost held the shared phrases: spoken (thinking) agreement over the checks
1,500-2,000 has mean >= 0.9 and minimum >= 0.8 (M1H: 0.96-1.00).  Exit 0 to start, 1 not to."""
import json, itertools, sys
import numpy as np
rows = [json.loads(l) for l in open('results/pick/G1Q/top_nocost_s0/language.jsonl')]
ag = {}
for r in rows:
    if not 1500 <= r['update'] <= 2000: continue
    L = r['lexicon']; ks = [k for k, v in L.items() if 'said_think' in v]
    core = [[tuple(m) for k in ks for m in L[k]['said_think'][i]] for i in range(len(L[ks[0]]['said_think']))]
    ag[r['update']] = float(np.mean([np.mean([a == b for a, b in zip(core[i], core[j])]) for i, j in itertools.combinations(range(len(core)), 2)]))
ok = len(ag) >= 5 and np.mean(list(ag.values())) >= 0.9 and min(ag.values()) >= 0.8
print('top_nocost spoken agreement 1,500-2,000:', {k: round(v, 2) for k, v in sorted(ag.items())}, '->', 'start G2' if ok else 'G2 NOT started')
sys.exit(0 if ok else 1)
