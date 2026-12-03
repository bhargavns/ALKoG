# Objects (E2): naming what is needed

Follows the [community study](../community/README.md), where briefings helped but the code stayed a
small set of whole-situation labels covering one or two glades, and food was never described.  This
study asks one question: **does how often something occurs decide whether it gets its own word or a
description built from its parts?**  Common kinds should get short, dedicated words; rare kinds should
be described part by part; kinds never seen before should still be described correctly from their
parts.

## The world (`env.py`)

* **Grid** 15 x 15 (walls on the border), home 3 x 3 in the centre; the forager starts in the middle
  of home.  60 ticks.
* **Objects.** 8 per map, on random cells outside home.  Each object has three parts with four
  values each: shape (block, ball, cone, ring), top (bare, cap, spike, leaf), colour (red, blue,
  yellow, green), so 64 kinds.
* **Frequency.** Kinds occur with Zipf frequencies (exponent 1) over the 56 training kinds, in a fixed
  random order: the most common kind is about 22% of targets, the top five about 50%, the rarest about
  0.4%.  Targets and the ordinary distractors are drawn from this distribution.
* **Look-alikes.** Every map holds two objects that differ from the target in exactly one part.
  The other five objects are drawn from the frequency distribution (never the target's kind), so
  exactly one object on the map is right.
* **Held out.** Eight kinds never occur in training, neither as target nor as distractor:
  block-bare-red, ball-cap-blue, cone-spike-yellow, ring-leaf-green, block-cap-yellow, ball-spike-green,
  cone-leaf-red, ring-bare-blue.  Each shape, top and colour appears in exactly two of them, and every
  part appears in training in other combinations.  Held-out test maps have a held-out target.

## The agents (`agents.py`)

| | Keeper (speaker) | Forager (listener) |
|---|---|---|
| knows | the needed object's three parts | nothing about the target except the message |
| sees | not the map | the 5 x 5 cells around itself, with every object's parts |
| does | speaks once, at tick 0: 16 symbols, up to 8, then STOP | moves (4 directions), stays, or picks up the object it stands on |

Four foragers, each with its own parameters, share one keeper (episode b belongs to forager b*4//B);
the keeper does not know which forager it is talking to.  The keeper sees the target as three parts,
the same features the forager sees; it never sees a kind's identity as a single unit.

What the forager heard steers how it sees (FiLM): each cell of its view is encoded on its own, then
scaled and shifted by amounts computed from the message, before the view is summarised.  It can so
look for what it was told about.  This is a generic way of combining a message with a view; nothing in
it knows that messages or objects have parts.  (Added after the pilots below: with a forager that
summarised its view without the message, even a perfect description was learned only slowly.)

## Rewards (team reward)

| event | reward |
|---|---|
| picks up the right object | +1.0, episode ends |
| picks up a wrong object | -0.5, episode ends |
| each tick | -0.01 |
| each symbol the keeper says | -0.02 (`--symbol-cost`) |
| time runs out | nothing extra |

Change from the proposal: the episode ends when an object is picked up, instead of when it is carried
home.  The walk home cost the same for right and wrong objects, so it lengthened episodes without
bearing on the question.

## Training (`train.py`)

Recurrent PPO for the foragers, as in the community study.  The keeper makes one decision per episode;
its advantage is the episode's return minus its value estimate, with the PPO clipped loss.  2,048
episodes per update, 3,000 updates.

**Gates**, added after local pilots, all with seed 0:

| pilot | result |
|---|---|
| full world, cost 0.02 from the start, 400 updates | the keeper fell silent within 25 updates |
| full world, no cost, 400 updates | the keeper talked, but right picks were 7.8% with the message and 7.7% without: the foragers only picked up the nearest object |
| world growing over the first third, cost from 40% to 60% of training, 900 updates | right picks matched a random pick at every stage (33% of 3 objects ... 12% of 8); the keeper fell silent once the cost began |
| same schedule, a fixed perfect description instead of the keeper (`--oracle`), 900 updates | right picks rose from 26% to 43% of 8 objects and were still rising: the foragers can use a good message, but slowly |
| gates (below), keeper and foragers learning together, 1,500 updates | right picks matched a random pick at every stage; the message never helped (gain about 0); the cost never started |
| gates, perfect description, forager with FiLM, 900 updates | 84% right of 8 objects (message gain 0.80); five of the six stage changes by mastery, full world by update 167 |
| gates, keeper and FiLM foragers learning together, 1,500 updates | message gain 0.39, 48% right of 8 objects and rising; the cost started at update 550 and sampled messages shortened from about 7 symbols to 3.  The greedy lexicon named only the five most common kinds (2-8 symbols each) and was silent for the other 51 training kinds: topsim 0.00, held-out right picks 21% |

So the world grows, and speaking starts to cost, when the agents are ready rather than at fixed times:

* **The world grows in stages**: (objects, placement radius) = (2, 2), (3, 3), (4, 3), (5, 4), (6, 5),
  (7, 5), (8, 6).  The first stage is the target and one look-alike, both in view from the start; the
  last is the full world.  A stage ends when right picks over the last 10 updates reach a quarter of
  the way from chance (1 / objects) to perfect, or after 6% of training (`--stage-max`).  Analysis
  always uses the full world.
* **The cost per symbol** is 0 until the world is full and the message is useful: every 25 updates,
  right picks are measured on 1,024 fresh maps with the message and with it blocked; once the
  difference reaches 0.10, the cost rises linearly to 0.02 over 20% of training (`--cost-ramp`).  If
  the message never becomes useful the cost never starts, and the run says so in `events.json`.  The
  question becomes whether frequency reshapes a language that already works.

Each run follows its own gates, so `silent_s` (no cost, its own stage timing) and `speak_s` may grow
their worlds at different times.  The conditions and pass lines below are unchanged.

## Exploratory: pushing toward words for parts (local pilots, seed 0, 1,500 updates)

The baseline pilot named only the five most common kinds.  Two changes to what the world asks for,
both options of `train.py` (defaults give E2 unchanged):

* **Requests that name only some parts** (`--parts 0.4,0.3,0.3`): 40% of requests name one part
  ("anything red": any red object is right), 30% two, 30% all three.  The keeper sees the named parts
  and which parts are named (15 inputs; E2 requests name all three).  Look-alikes differ in a named
  part.  Measures added: the greedy word for each single-part request, how many of the 12 differ, and
  how much of each part's word reappears in the full messages of kinds with that part (against the
  same with full messages scrambled across kinds).
* **Independent part frequencies** (`--frequency parts`): each part is Zipf over its four values on
  its own, and a kind's frequency is the product.  With Zipf over whole kinds, the common parts always
  come together (green is mostly ball-bare-green), so nothing separates them.

| pilot | message gain | right picks (8 objects) | lexicon |
|---|---|---|---|
| partial requests, Zipf over kinds | 0.28 (cost on from update 625) | 43% | three messages: one for ball-bare-green, also used for "ball", "bare" and "green"; one for ball-cap-green and "cap"; `14` for everything else.  Part-word reuse 0.70 against 0.67 by chance |
| partial requests, independent parts | 0.06 (cost never started) | 27% | five messages for the three most common kinds and a few single parts; `5 5 5 5 5 5 5 5` for everything else.  Reuse 0.67 against 0.64 |

Neither produced words for parts.  The keeper keeps converging on labels for the few most common
requests plus one catch-all message, and partial requests made the message slower to become useful.

## Exploratory: keeper generations (`--generation`, `--bottleneck`)

From `--generation-start` (a third of training) on, every `--generation` updates a fresh keeper
replaces the old one.  It first imitates the old keeper's greedy messages (300 Adam steps) on a fixed
set of `--bottleneck` requests drawn as in training, so common requests are likely to be in it and rare
ones not, then carries on with PPO.  The foragers stay.  `--bottleneck 0`: imitation on fresh requests
at every step (no bottleneck).

Local pilot: E2 (all parts named, Zipf over kinds), seed 0, 3,000 updates, a new keeper every 500
updates from update 1,000, bottleneck 32.  Compared with the 1,500-update pilot without generations
(so twice the training; no matched control yet):

| | no generations, 1,500 updates | generations, 3,000 updates |
|---|---|---|
| right picks (8 objects), with / blocked | 46% / 11% | 57% / 11% |
| distinct messages for the 56 training kinds | 5 | 12 |
| topsim; posdis; bosdis | 0.00; 0.02; 0.02 | 0.07; 0.10; 0.16 |
| decomposability (chance) | 0.04 (0.03) | 0.33 (0.26) |
| held-out right picks | 21% | 15% |

Each new keeper reproduced the 32 requests it learned from exactly, and matched the old keeper on 79-86%
of fresh requests.  Right picks dipped by about 3 points after each handover and recovered.  Some
symbols recur across kinds sharing a part: `14` appears in the messages of all four capped kinds that
speak (ball-cap-green `14 14 4`, cone-cap-yellow, ring-cap-blue, cone-cap-green `14`) and in the
held-out ball-cap-blue `14 14 15`.  Most rarer kinds are still silent.

**Batch with matched controls** (`scripts/slurm/objects.sh`, 3 seeds each, 3,000 updates, E2 defaults
otherwise), replacing the conditions below for this batch:

| run | keeper | what it tests |
|---|---|---|
| `speak_s` | one keeper throughout | matched control: same length, no generations |
| `silent_s` | no message | baseline for pass lines 1 and 2 |
| `gen_s` | new keeper every 500 updates from update 1,000, bottleneck 32 | generations with a bottleneck |
| `nobottleneck_s` | new keeper at the same times, imitating on fresh requests | is it the bottleneck, or only the handovers? |

**Tight channel** (`--vocab`, `--max-len`; `scripts/slurm/channel.sh`).  With 16 symbols and up to 8
per message there is room for an arbitrary label per kind, so nothing forces symbols to be reused.
This pilot lets the keeper use 4 symbols and at most 3 per message: 84 possible messages for 64 kinds.
`tight_s` keeps one keeper; `tightgen_s` adds generations as in `gen_s`.  Same pass rule as below,
comparing `tightgen_s` and `tight_s` with `speak_s`.

**Pressure pilot** (`scripts/slurm/pressure.sh`, 2 seeds each, all with the tight channel):
`tightil_s` (a new keeper every 250 updates, learning from 16 requests), `tightflat_s` (Zipf 0.5: the
top 5 kinds are 24% of requests instead of 50%, the rarest 1.0% instead of 0.4%), `tightall_s` (both).
Exploratory: no matched controls at Zipf 0.5, so its frequency measures are not comparable with the
other runs; structure and usefulness are.

Fixed before the runs: generations help structure if `gen_s` beats both `speak_s` and `nobottleneck_s`
on topsim and on max(posdis, bosdis) in at least 2 of 3 seed pairings, with right picks no more than
0.05 below `speak_s`.  Pass lines 1-4 below are reported for every condition as before.

## Conditions (3 seeds each)

| run | symbol cost | frequencies | what it tests |
|---|---|---|---|
| `speak_s` | 0.02 | Zipf | the main condition |
| `silent_s` | - | Zipf | no message: what the forager does alone |
| `nocost_s` | 0 | Zipf | does speaking need a cost for frequency to shape the code? |
| `uniform_s` | 0.02 | uniform | control: with no frequency differences, length should not track frequency |

## Measures (`analysis.py`)

With greedy speaking the keeper's language is a lexicon: one message per kind, 64 in all.

* **Success** (right picks), wrong picks, timeouts and return, against `silent_s`; also with the
  message blocked or shuffled between episodes.
* **Held out**: the same on maps whose target is a held-out kind.
* **Structure** over the lexicon: topographic similarity (part differences against edit distance),
  positional and bag-of-symbols disentanglement with shape, top and colour as the facts.
* **Decomposability** of each kind's message: a linear decoder trained on the messages of all other
  kinds reads this kind's shape, top and colour from its message; the score is the share of the three
  read correctly.  A dedicated word for a kind scores low; a part-by-part description scores high.  Reported with a
  chance level: the same messages assigned to kinds at random.
* **Frequency**: across the 56 training kinds, rank correlation of frequency with message length, and
  of frequency with decomposability.

## Pass lines, fixed before any run (a condition passes if 2 of 3 seeds do)

1. **Useful.** Return at least 0.3 above `silent_s`, and blocking or shuffling removes at least half
   the gain.
2. **Held out.** On held-out maps, return at least 0.3 above `silent_s` on the same maps.
3. **Structure.** Topographic similarity >= 0.4 and max(positional, bag-of-symbols disentanglement)
   >= 0.2.
4. **Frequency** (`speak_s` only).  Rank correlation of frequency with length <= -0.3 (common kinds
   get shorter messages) and of frequency with decomposability <= -0.3 (common kinds get less
   part-by-part messages).  `uniform_s` cannot be tested this way and serves only to check that the
   measures read no effect where no frequency differences exist; `nocost_s` is compared descriptively.
  `uniform_s` is compared with `silent_s` (trained with Zipf frequencies) evaluated on uniform maps,
  so its lines 1 and 2 are only indicative.

Predictions: 1 passes; 2 passes in at least one seed; 3 is borderline; 4 fails or is weak, because
the iterated-learning result (frequent forms stay holistic, rare ones become compositional) needs
transmission across generations, which this baseline does not have.  `nocost_s` has longer messages
and no relation between frequency and length.

## Running

    python -m foraging.objects.train --output results/objects/speak_0 --seed 0
    python -m foraging.objects.train --output results/objects/silent_0 --seed 0 --silent
    python -m foraging.objects.train --output results/objects/nocost_0 --seed 0 --symbol-cost 0
    python -m foraging.objects.train --output results/objects/uniform_0 --seed 0 --zipf 0
    python -m foraging.objects.train --output results/objects/gen_0 --seed 0 --generation 500
    python -m foraging.objects.train --output results/objects/nobottleneck_0 --seed 0 --generation 500 --bottleneck 0
    python -m foraging.objects.analysis --summarise results/objects

On a Slurm node: `scripts/slurm/objects.sh`.
