# A graded code: the keeper describes new objects with one learned dial

*Describe study (E3), December 2026.  Preserved on branch `finding-graded-code`.*

## In one paragraph

In a foraging world with 625 kinds of object built from four parts, a speaker (the keeper) and four
listeners (foragers) were trained with reinforcement only.  Given patience, they invented a code that lets the
foragers find **objects they have never seen** far more often than by chance: 0.38 right picks against 0.12
with the message blocked.  The code is not made of words.  The keeper repeats one symbol a number of times,
and that number is close to a **sum of contributions, one for each part of the target**: a cup adds about
+1.1, a block −0.9, white +1.3, yellow −0.8, dotted +1.3 and so on.  The sum explains 76% of the variation
in the count on never-seen kinds.  Low sums are said with a second symbol, whose contributions are almost the
exact mirror (correlation −0.94), so the whole code is **one signed dial**.  A second run, trained
differently, invented the same kind of code with different symbols (R² 0.75).  Our word-based measures
(part words, topographic similarity) score these languages near zero; a probe for single part values is
near chance.  The structure is only visible as an additive model of symbol counts.

| keeper | right picks | blocked | never-seen kinds | blocked | count code R², never-seen | part-value probe, never-seen (chance 0.20) |
|---|---|---|---|---|---|---|
| patient nursery (`patient_0`) | 0.38 | 0.11 | **0.38** | 0.12 | **0.76** | 0.26 |
| tail-gated (`tailgate_0`) | 0.59 | 0.07 | 0.31 | 0.11 | **0.75** | 0.28 |
| describe pilot (`describe_0`) | 0.59 | 0.10 | 0.19 | 0.16 | 0.22 | 0.21 |
| scripted part-by-part (`oracle_0`) | 0.99 | 0.13 | 0.97 | 0.12 | 0.29 | **1.00** |

![Training curve](../results/graded_code/training_curve.png)

![Count code](../results/graded_code/count_code.png)

## 1. The question

The project asks whether environmental pressures make RL agents develop compositional language.  The working
hypothesis is about frequency: frequent things get their own words; rare things get descriptions built
from parts.  The objects study (E2) produced only the first half: arbitrary labels for common kinds,
silence for the rest.  The describe world (E3) was built to make descriptions necessary.

## 2. The world, the agents and training

All code is in `foraging/describe/` (world `env.py`, agents `agents.py`, training `train.py`, measures
`analysis.py`, this report `graded_code.py`).  Full design: `foraging/describe/README.md`.

**World.**  A 15 × 15 grid with a home in the centre; up to 8 objects; 60 ticks; a forager picks one object
up and the episode ends (+1 right, −0.5 wrong, −0.01 per tick, a cost per symbol once speaking is useful).

* Objects have four parts with five values each (shape: block, ball, cone, ring, cup; top: bare, cap, spike,
  leaf, horn; colour: red, blue, yellow, green, white; pattern: plain, striped, spotted, checked, dotted):
  625 kinds.  60 kinds are **held out**: never a target or any other object in training, but every value
  and every pair of values still occurs.
* Each map needs a chosen set of the target's parts to pick it out: for each needed part there is a
  look-alike that matches the target in everything else, and every other object differs in at least one
  needed part.
* In the main design 8 "head" kinds take half the requests.  The run at the centre of this note, the
  **patient nursery**, has no head (`--head-share 0`) and needs exactly one part on every map
  (`--p-need 1,0,0,0`): a description naming one value solves every map.

**Agents.**  The keeper knows the target's four parts and sees the other objects on the map as an
unordered set (each encoded with the target by one small network, then summed).  It speaks once, at tick
0: up to 8 symbols from 16, then STOP.  Four foragers (each plays a quarter of the episodes) see a local
view of the grid (wall, home, object, and the 20 part values per cell), hear the message through a
recurrent encoder, and act through a FiLM-conditioned recurrent policy.

**Training.**  Recurrent PPO; 2,048 episodes per update; 3,000 updates; learning rate 3e-4.  The keeper's
single decision earns the episode's return.  The world grows from 2 objects to 8 in stages: a stage ends when
right picks over the last 10 updates reach chance + 0.25 × (1 − chance), or after `stage_max` × updates.
The symbol cost (0.02 per symbol) starts once blocking the message lowers right picks by 0.10 at 8 objects,
then ramps over 20% of training.

## 3. How we got here

| run | change | what happened |
|---|---|---|
| `describe_0` (pilot) | main design | Head kinds got stable holistic names (99% right); tail kinds left near silent (0.20 vs 0.15 blocked).  The curriculum advanced on head mastery alone, and every later stage on the time limit. |
| `tailgate_0` | gates on tail targets only, stage limit 300 updates | Tail improved (0.31, gain 0.20 on tail at the end); no part words.  Later found to carry a graded code. |
| `oracle_0` | scripted keeper says (part, value) for each needed part; foragers learn | 0.99 right, 0.97 on never-seen kinds: the foragers can use a part-by-part language perfectly.  The bottleneck is the speaker. |
| nursery (Blanca, 3 seeds) | one part needed, no head; default stage limit 180 | At chance at every stage; the world grew on the time limit. |
| **`patient_0`** | the nursery with **no stage time limit** | **2,000 updates at chance at 2 objects, then every stage mastered within 750 updates**; 0.38 vs 0.12 on never-seen kinds. |

The breakthrough needed patience: every earlier curriculum moved on after at most 300 updates per stage.

## 4. What the agents invented

### The keeper's messages (`patient_0`)

Only 49 different messages occur on 4,000 one-part maps.  The most common: `13` (598), `13 13` (449),
`13 13 13` (297), `13 13 13 13` (213), `5 9 5` (210), `1 1 1 1 1 1 1 1` (210), `5 9` (199),
`13 13 13 13 13` (175).

The two most common messages for each part value, on maps where only that part is needed (40 tail kinds each):

| value | messages | value | messages |
|---|---|---|---|
| block | `1 1 1 1 1 1 1 1` ×5, `5 9 5` ×4 | bare | `13 13 13` ×8, `13` ×6 |
| ball | `1 1 1 5 1 1 5 1` ×4, `13 13` ×4 | cap | `13` ×6, `1 1 1 1 1 1 1 1` ×4 |
| cone | `13` ×7, `13 13 13 13` ×5 | spike | `13 13` ×7, `13` ×5 |
| ring | `13 13` ×7, `13` ×5 | leaf | `13 13 13` ×6, `13 13` ×6 |
| cup | `13 13 13` ×5, `13` ×4 | horn | `5 5 9 5` ×5, `1 1 1 1 1 1 1 1` ×5 |
| red | `5 9` ×5, `5 5 5 5 9 5 9` ×4 | plain | `13` ×6, `13 13` ×5 |
| blue | `13 13` ×8, `13` ×5 | striped | `13` ×10, `13 13` ×3 |
| yellow | `1 1 1 1 1 1 1 1` ×4, `1 5 5 5 5 5 5 5` ×4 | spotted | `13 13` ×7, `13` ×7 |
| green | `13 13` ×9, `13 13 13 13 13` ×6 | checked | `1 1 1 1 1 1 1 1` ×6, `5 9 5` ×4 |
| white | `13` ×9, `13 13 13 13 13` ×7 | dotted | `13` ×9, `13 13` ×8 |

No value has its own message: the message depends on the whole target, not on one part.

### The dial

How many times the keeper says 13 is close to a sum over the target's parts (least squares on 3,000 tail
kinds; R² 0.75 on fresh tail kinds, **0.76 on never-seen kinds**).  The contributions:

| shape | | top | | colour | | pattern | |
|---|---|---|---|---|---|---|---|
| block | −0.85 | bare | +1.13 | red | −0.43 | plain | −0.50 |
| ball | −0.34 | cap | −0.57 | blue | +0.08 | striped | −0.22 |
| cone | +0.13 | spike | +0.04 | yellow | −0.81 | spotted | +0.79 |
| ring | +0.68 | leaf | +0.71 | green | +0.59 | checked | −0.66 |
| cup | +1.07 | horn | −0.63 | white | +1.25 | dotted | +1.26 |

The count of symbol 1 is also additive (R² 0.66 on never-seen kinds), with contributions that mirror those of
13 (correlation −0.94): block +2.04, yellow +2.28, cap +1.26, horn +1.24, checked +1.22; white −1.02,
dotted −0.97.  So the keeper computes **one score** per target and says it as a run of 13s when it is high
and a run of 1s when it is low; the count is clipped at zero, which is why the scatter above bends at the
bottom.  The foragers can then compare the heard score with the score of each object they see.

### The same kind of code in another run

`tailgate_0` (main world, tail-gated curriculum) uses a different alphabet: messages such as silence, `14`,
`14 14`, `6 6 14`, `6 14 14`, `6 6 6 14`.  The count of symbol 6 is additive over the target's parts with
R² 0.70 on fresh tail kinds and 0.75 on never-seen kinds (red +0.71, white +0.62, dotted +1.22, spotted
+0.63; block −0.55, plain −0.60, yellow −0.46).  Two runs with different curricula and different symbols
reached the same kind of code.

## 5. How the messages were analysed

All language measures use the keeper's greedy message on constructed full maps (8 objects), where the test
chooses the target and which parts are needed.  "Never-seen" always means the 60 held-out kinds.

1. **Part words (fixed before any run).**  For each part value, the symbol or adjacent pair most present in
   its messages and least present in the messages for the part's other values; a word if it appears in
   ≥ 70% of its value's messages and ≤ 30% of each other value's.  Result: 0 of 20 in every learned run.
2. **Linear probe (added after the pilot).**  For each part, logistic regression from message features to
   the target's value of that part.  Features: count of each symbol, the symbol at each of the 8 positions
   (STOP after the end), and the length.  Trained on messages for half the tail kinds, tested on the other
   half and on held-out kinds; on one-part maps and on all-parts maps.  It reads the scripted
   part-by-part language perfectly (1.00) and arbitrary per-kind names at chance (unit test).  On the
   learned keepers: 0.21–0.28.
3. **What else the message might say.**  A small MLP (one hidden layer of 128) trained on 4,000 one-part
   maps, tested on 1,500 held-out maps: the **needed part** (0.24–0.27, chance 0.25), the needed part and
   its value together (0.08–0.09, chance 0.05), each part value
   (0.21–0.39).  The message says little about any single part and nothing about which part matters.
4. **Count code (the measure that found it).**  For each symbol used at least 0.2 times per message, fit
   *count of the symbol = intercept + Σ over parts of an effect for the target's value* by least squares on
   tail kinds; report R² on fresh tail kinds and on held-out kinds.  Checked on scripted keepers: R² above
   0.95 for the part-by-part language (count of symbol 4 + v = parts with value v), below 0.2 for arbitrary
   names.
5. **Stability.**  The same target on four maps, each needing a different part: the share of targets with
   one identical message on all four.  Pilot 0.98 (names), `tailgate_0` 0.74, `patient_0` 0.33.

Why the probes miss it: one number cannot carry four part values.  Many combinations share a sum, so no
single value can be read back, yet the sum still separates most targets from the other objects on a map.

## 6. What it means, and what it does not

* **Systematic, and it carries over.**  A message's meaning is built from the parts' meanings, by addition
  rather than by order or by words, so it works for kinds never seen.  This is compositional in the broad
  sense (the meaning of the whole is a function of the meanings of the parts) but not in the sense of
  discrete words.
* **It explains the ceiling.**  One score cannot separate every combination; with 8 objects some share a
  score with the target.  Right picks stall near 0.38; the scripted language gives 0.97.
* **It explains why word-based measures read zero** and why topographic similarity is low (0.15) while
  generalisation is real; a concrete case of generalisation without measured compositionality (as
  Chaabouni et al., 2020, reported for other games).
* **Caveats.**  One seed per run; 3,000 updates, so `patient_0` had only about 150 updates at 8 objects
  before training ended; greedy messages; the dial explains 76% of the count, and the message also changes
  with the map (stability 0.33), which we have not explained.  The three-seed, 6,000-update patient batch
  on Blanca tests whether the breakthrough and the code recur.

**Open question.**  What turns a dial into words?  Candidates: maps where one score cannot separate the
objects (more look-alikes sharing a sum), a need to say *which* part matters, a bigger channel cost per
symbol, or a short scaffold that shows the value of naming parts.

## 7. Reproducing from scratch

Environment used: Python 3.11.9, torch 2.14.1 (CUDA 13.0), numpy 2.4.6, matplotlib 3.11.2 (figures only);
an NVIDIA RTX 4060 Ti.  A 3,000-update run takes about 53 minutes on that GPU.

```
git clone https://github.com/bhargavns/ALKoG && cd ALKoG && git checkout finding-graded-code
python -m venv .venv && .venv/bin/pip install -r requirements.txt matplotlib     # Windows: .venv\Scripts\pip
export PYTHONPATH=.
python -m pytest -q tests/test_describe.py                                          # 13 tests

# the run at the centre of this note
python -m foraging.describe.train --output results/describe_diag/patient_0 --seed 0 --updates 3000 \
    --p-need 1,0,0,0 --head-share 0 --stage-max 1.0
# the comparisons
python -m foraging.describe.train --output results/describe_diag/tailgate_0 --seed 0 --tail-gate --stage-max 0.1
python -m foraging.describe.train --output results/describe_pilot/describe_0 --seed 0
python -m foraging.describe.train --output results/describe_diag/oracle_0 --seed 0 --oracle --symbol-cost 0

# the standard analysis (pass lines, probe, count code) and this report
python -m foraging.describe.analysis --run results/describe_diag/patient_0
python -m foraging.describe.graded_code --out results/graded_code --runs results/describe_diag/patient_0 \
    results/describe_diag/tailgate_0 results/describe_pilot/describe_0 results/describe_diag/oracle_0
```

GPU results are not bit-for-bit reproducible; with the same seed expect the same kind of outcome, not the
same numbers.  In particular, how long the plateau lasts may vary.  To analyse without training, use the
saved checkpoints on this branch (`results/*/*/checkpoint.pt`).

## 8. Files on this branch

* `docs/graded_code.md`: this note.
* `foraging/describe/`: world, agents, training, analysis (with the probe and count code), `graded_code.py`.
* `results/describe_diag/{patient_0,tailgate_0,oracle_0}/` and `results/describe_pilot/describe_0/`: final
  checkpoints (kept here on purpose, though `*.pt` is normally ignored), configs, curves, events,
  `analysis.json`, and training logs.
* `results/graded_code/`: `report.json` (every number above) and the two figures.
* `tests/test_describe.py`: rule checks for the world and the measures, including scripted part-by-part and
  holistic keepers.
