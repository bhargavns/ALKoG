# The pick game and the memory speaker (M1h)

A fast testbed for language among agents.  Each episode a speaker sees a target object among 8 on a map and sends a
message; a listener reads it and picks one object.  No walking: one decision per episode, so a 4,000-update run takes
a few hours instead of days.  The objects, prototypes, departures and foils are those of the grid world
(`foraging/describe`, `ProtoWorld`).

This branch holds the working implementation of **M1h**: a community that keeps a taught language without its
teachers and uses new nouns from the moment they arrive.  Results are from **one seed** and are leads, not claims.

## The world (`world.py`, `adults.py`)

* 14 shapes: 8 founding, 6 arriving late (one every 400 updates from update 1,600).  Each shape has 3 parts; each
  part takes one of 5 values.  An object is a shape's prototype (its typical values) or departs from it in one part.
* Maps hold 8 objects: the target, the typical version of its shape (contrast), look-alikes of other shapes with the
  same departure, a same-shape object departing in another part, and a value foil.
* Words: 14 nouns, 3 part words, 5 value words shared by all parts, STOP.
* Adults (scripted, `adults.py`) say only what the map needs: the noun for a typical object, noun + part + value for
  a departure ("vase top red").

## The agents (`agents.py`, `recall.py`, `think.py`)

Five agents; each speaks and listens.

* **Speaker network** (GRU).  Proposes candidate phrases; learns by imitating the adults and by habit (saying again
  what its thought chose and was understood).
* **Memory listener** (`recall.MemoryListener`).  Reads a message by recollection: a store of understood episodes,
  keyed by words and adjacent word pairs, each holding the features of what it was about (half-life 20 updates,
  1.5% of episodes kept).  A small network compares each object on the map with what the keys bring back and picks.
* **Phrase memory** (`think.PhraseMemory`).  Which first words and word pairs have been heard to work (half-life
  500); from it every phrase of up to 3 symbols built from heard pieces is a candidate.
* **Slow store** (`recall.SlowStore`, new in M1h).  The same kind of store with a half-life of 500 updates: what the
  words have long meant.
* **The thought** (`think.think`).  Before speaking, the agent scores every candidate (the phrase memory's and 17 of
  its network's) and says the best:

  `score = log P(own listener picks the target | phrase) + γ · anchor − c · length`

  with the speaker network given no vote (β = 0), γ = 0.1 and c = 0.001.  The **anchor** sums, over the target's
  feature groups (shape, each part), the best lift any word or pair of the phrase gives the target's value in the
  slow store: do these words, as they were long used, fit the target?  A word never remembered is neutral; the right
  noun lifts the shape and a borrowed one does not.

Training is PPO for speaker and listeners; the memory stores remember the episodes understood.  Every message an
agent speaks from update 900 is a thought (`think_share` 1.0).

## Schedule (`train.py`, `Schedule`)

Nursery (adults speak, to update 900), handover (adults gone by ~1,000).  Each new noun: naming (100 updates; adults
back for ~42% of episodes), modelling (100 updates; ~10%), use (200 updates, no adults).  Updates 1,000-1,600 were
the longest stretch with no adults (600 updates).

## Running

```
PYTHONPATH=. python -m foraging.pick.run M1H --seeds 0 --only memory_speaker_anchor     # ~6 h on one GPU
PYTHONPATH=. python -m foraging.pick.watch results/pick/M1H/memory_speaker_anchor_s0     # progress
CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -m pytest tests/test_pick.py                  # ~35 min on the CPU
```

Presets are in `experiments.py` (`EXPERIMENTS['M1H']`); `scripts/local/m1h_launch.sh` is the launch used.  Logs:
`train.jsonl` (every 25 updates), `checks.jsonl` (the property battery, every 100), `language.jsonl` (every agent's
message for every kind), `agents.pt` and `agents_arrival{j}.pt` (not committed).

## Results (seed 0; run stopped at update 3,900 of 4,000 by a machine power-off)

Logs are in `results/pick/M1H/memory_speaker_anchor_s0/` and `results/pick/M1H.log`.

| | M1H (this) | M1F2 (network speaker votes) | M1G memory speaker (no anchor) |
|---|---|---|---|
| value words between namings | 15/15 | 14.8/15 | 0.4-6/15 |
| nouns between namings | 8/8 | 8/8 | 0-4 |
| agreement between namings | 1.00 | 0.94 | 0.29-0.75 |
| new noun said on arrival (thinking) | 0.98-1.00 | 0.49-0.72 | 0.28-0.52 |
| new noun understood on arrival | 0.92-0.98 | 0.64-0.70 | ~0.95 |
| never-met variants understood (thinking) | 1.00 | - | - |

* A dip at the check after each modelling (agreement 0.44-0.78) is gone within 100 updates.
* Messages are noun + part + value and built from parts: the same five agents say the same phrase for each variant
  (e.g. `12 15 17`, `12 15 18`, `12 16 17`).

**Known measurement fault.**  `Battery.noun_use` counts a noun's word only when the speaker's phrase for the typical
object is 1-2 symbols; M1H uses 3, so "own noun" reads 0.00 after each naming.  The figures above count the noun
symbol itself (scratch replay of the saved agents; to be fixed in `measure.py`).

## What the offline checks on the saved agents showed

* **Is it the store's design?**  Reading messages with the store alone (best lift per group, no network): 0.50-0.65
  right on trained and never-met kinds against the network's 1.00.  87-95% of its errors pick the typical version of
  the target's shape: the noun brings back the prototype's values, and a store cannot tell that a modifier was said
  because the object departs.  The network learned that reading (markedness, on the listening side).
* **Over-description.**  The thinking speaker says the full phrase even for typical objects (bare noun 0.00; the
  adults say the bare noun).  Cause: the anchor rewards every word that fits the target.  Replaying the thought with
  a word cost of 0.05 instead of 0.001 gives the bare noun for typical objects 1.00 with departures unchanged
  (adults' phrase 1.00, understood 1.00, no borrowing).  Cost 0.02 (the reward's): 0.58.  Variants that change the
  anchor's formula (count only what is new; average fit; penalty only) either change nothing or harm departures.
* **Cheaper thought** (only the network's 64 likeliest phrases checked): on arrival the new noun is said
  0.96-1.00 (full: 0.98-1.00) and understood 0.87-0.96 (full: 0.92-0.98); settled nouns identical.

## What is built in

* Faculties: remembering understood episodes, forgetting, trying a phrase on oneself before saying it.
* Format (does part of the work): keys = words and adjacent pairs; the world's feature groups; the lift formulas;
  the anchor's sum over groups; the 3-symbol cap; the candidate list (`think_open`: any heard first word may take
  any word heard after some first word, a bias towards recombination).

## What M1H does not show

Claim level: the language is *maintained* with the adults visiting, not *transmitted* (no turnover) and not
*emerged* (the grammar is taught).  One seed.  The longest adult-free stretch was 600 updates.
