# Describe (E3): words for the common, descriptions for the rest

Follows the [objects study](../objects/README.md) (E2), where the keeper named the few most common kinds
with arbitrary labels and left the rest silent, with or without keeper generations and with a channel
of only 84 messages.  In E2 memorising a few labels collected most of the reward: the kinds to talk
about were few and fixed, rare kinds carried almost no reward, training never asked for anything new,
and the keeper could not see what needed saying.  This study changes the world on two of those counts.

**Question.** When most requests are for things too varied to memorise, and what must be said changes
from map to map, do agents name the common few with words and describe the rest from their parts, and do
the descriptions work for objects never seen?

## The world (`env.py`)

As E2 (15 x 15 grid, home in the centre, 60 ticks, 8 objects, the forager picks one up and the episode
ends), except:

* **Four parts, five values each, 625 kinds:** shape (block, ball, cone, ring, cup), top (bare, cap,
  spike, leaf, horn), colour (red, blue, yellow, green, white), pattern (plain, striped, spotted,
  checked, dotted).
* **Held out:** 60 kinds, drawn at random with every part value among them, never occur in training,
  as target or as any other object.  Every pair of part values still occurs in training.
* **Head and tail (B).**  8 fixed head kinds take half of all requests, Zipf within the head (the most
  common about 18% of all requests, the eighth about 2%).  The other half is spread evenly over the
  remaining 557 training kinds (about 0.09% each).  Other objects are drawn from the same distribution.
* **What must be said changes from map to map (C).**  Each map is built so that one set of the
  target's parts is needed to pick it out: 1 part (30% of maps), 2 (40%), 3 (20%) or all 4 (10%), never
  more than the map's objects minus one.  For each needed part there is a look-alike that matches the
  target in everything else; every other object differs from the target in at least one needed part.
  So naming the needed parts is enough and each of them is necessary.  A label for the whole kind also
  always works.

## The agents (`agents.py`)

* **Keeper.**  Knows the target's four parts and sees every other object on the map as an unordered set
  (parts only, no positions).  Each object is encoded by the same small network together with the
  target, and the encodings are summed; nothing says which parts matter.  Speaks once at tick 0: 16
  symbols, up to 8, then STOP.
* **Forager.**  The E2 FiLM forager with the larger view (23 channels: wall, home, object, the 20 part
  values).

## Rewards and training

As E2: +1 for the right object, -0.5 for a wrong one (both end the episode), -0.01 per tick, -0.02 per
symbol once the message is useful.  Recurrent PPO, 2,048 episodes per update, 3,000 updates; the world
grows from 2 objects to 8 as the foragers master it, and the symbol cost starts once blocking the
message lowers right picks by 0.10, then rises over 20% of training.

## Conditions (3 seeds each)

| run | open tail | keeper sees the map | tests |
|---|---|---|---|
| `describe_s` | yes | yes | the main condition |
| `blind_s` (`--blind`) | yes | no | is seeing the map needed? |
| `closed_s` (`--closed`) | no: Zipf over 56 kinds, as E2 | yes | is the open tail needed? |
| `silent_s` (`--silent`) | yes | no message | baseline |

## Measures (`analysis.py`)

Language measures use the keeper's greedy message on full maps where the test chooses the target and
which of its parts are needed.

* **Usefulness:** right picks with the message, blocked, shuffled; by head and tail target; by the
  number of parts needed; on held-out targets with and without the message.
* **Part words.**  For each part value, 40 tail kinds with that value on maps where only that part is
  needed.  The value's word is the symbol or adjacent symbol pair most present in those messages and
  least present in the messages for the part's other values.  It counts as a word if it is in >= 70% of
  its value's messages and <= 30% of each other value's.
* **Combination.**  Maps where two parts are needed (60 tail kinds per pair of parts): the share of
  messages that hold both parts' words, and how consistent their order is.
* **Context.**  100 tail kinds, each on four maps needing a different single part: does the message
  change with what is needed, and does it hold the needed part's word?
* **Head words.**  Each head kind on 20 maps: how often its message is the same; median message length
  for head and tail targets on training-like maps.
* **Synthesis.**  Held-out targets on full maps; the message is built from the learned part words of the
  needed parts, in the learned order.  Right picks where every needed word exists, against silence.
* **Structure:** topographic similarity, positional and bag-of-symbols disentanglement over messages for
  the 8 head and 300 tail kinds on maps where all four parts are needed.

Added after the pilot, reported beside the pass lines (they do not change them):

* **Probe.**  For each part, a linear read-out of the part's value from the message (symbol counts, symbol
  at each position, length), trained on half the tail kinds and tested on the other half and on held-out
  kinds; one-part maps and all-parts maps.  Chance 0.2.
* **Count code.**  For each symbol, how well an additive model over the target's part values predicts how
  many times the symbol appears (R2 on fresh tail kinds and on held-out kinds).  This finds a graded code,
  where each part value pushes a count up or down, which carries over to new kinds without words.

The measures were checked on a scripted keeper with a perfect part-by-part language
(`tests/test_describe.py`): 20 of 20 part words, both words on every two-part map, consistent order,
topographic similarity above 0.8.

## Pass lines, fixed before any run (a condition passes if 2 of 3 seeds do)

1. **Useful.**  Right picks at least 0.30 above blocked.
2. **New objects.**  On held-out targets, right picks at least 0.30 above blocked.
3. **Part words.**  At least 15 of the 20 part values have a word.
4. **Combination.**  On two-part maps at least 50% of messages hold both needed words, and right picks
   on two-part maps are at least 0.30 above blocked.
5. **Words versus descriptions.**  Head messages are shorter than tail messages (median), a head kind's
   message is the same on >= 80% of maps, and tail messages change with what is needed for >= 50% of
   kinds.

Predictions: 1 passes; 2 and 3 are plausible for `describe`; 4 is the real test (no speaker has yet
combined words in any of our worlds); 5 probably passes on length, uncertain on stability.  `blind`
fails the context part of 5; `closed` falls back to E2-style labels and silence.

## Pilot (seed 0, `describe`) and follow-ups

The pilot passed only line 1 (right 0.59, blocked 0.09).  Head kinds got stable holistic words (99% right,
median length 5); tail targets were left almost silent (20% right vs 15% blocked), with 0 of 20 part
words.  Tail messages had shrunk before the symbol cost began, and the world grew on head mastery alone.
Follow-ups:

* **Tail gate** (`--tail-gate`): the world grows, and the cost starts, on right picks and message gain for
  tail targets only.
* **Perfect description** (`--oracle`): a scripted keeper names each needed part as (part, value), symbols
  0-3 then 4-8; only the foragers learn.  Can the forager use descriptions in this world at all?
* **Nursery** (`--p-need 1,0,0,0`, with and without `--head-share 0`): every map needs exactly one part, so
  20 value words solve everything; with no head, a label for a common kind cannot stand in for them.
  Cluster batch: `scripts/slurm/describe.sh`.

## Toward words: pressures against the graded code

The patient nursery's keeper invented one signed dial (`docs/graded_code.md` on branch
`finding-graded-code`): a symbol repeated a number of times close to a sum of contributions from the
target's parts.  Two pressures meant to make a dial insufficient:

* **Short messages** (`--max-len 3`, all 16 symbols): a repeated symbol has only a few levels, so meaning
  must move into which symbols are said.
* **Category requests** (`--category`): a request names only the needed parts ("the white one", "the white
  cup"); the right pick is the one object that fits.  The keeper knows only the request, not the target's
  other parts and not the map; otherwise it could find the fitting object and describe that object with a
  dial.  A sum over parts cannot tell "white" from "cup" when their contributions are alike, and the
  forager must apply the sign to every object it sees, so each requested value needs a sign of its own.
  With `--p-need 1,0,0,0` there are 20 requests (one per value); with more parts needed, combinations.

## Running

    python -m foraging.describe.train --output results/describe/describe_0 --seed 0
    python -m foraging.describe.train --output results/describe/silent_0 --seed 0 --silent
    python -m foraging.describe.analysis --summarise results/describe
