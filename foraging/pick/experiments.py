"""The experiments of notes/plan_experiments.md as presets: experiment -> condition -> settings.

A condition is a dict of TrainCfg fields; the key 'world' holds WorldCfg fields.  `base` (run.py --base) is laid
under every condition of E2-E5: it is the pressure that won E1 ('category', 'minimal', 'both' or 'none').
"""
from .train import TrainCfg
from .world import WorldCfg

BASES = dict(none={}, category=dict(p_category=0.3), minimal=dict(sees_map=True, odd1=0.6),
             both=dict(p_category=0.3, sees_map=True, odd1=0.6))

LIFE = dict(agents=6, turnover=400, updates=8500)          # founders adult at 1,300; three full turnovers by 8,500
TWO = dict(nursery_extra=1100, updates=3400)                # nursery to 1,600, adult at 2,000

EXPERIMENTS = dict(
    E0=dict(
        base5=dict(world=dict(n_shapes=5)),
        base10=dict(),
    ),
    E1=dict(
        A_baseline=dict(),
        B_category=dict(world=BASES['category']),
        C_minimal=dict(world=BASES['minimal']),
        D_both=dict(world=BASES['both']),
    ),
    E1x=dict(                                               # alternatives if no E1 condition passes; one at a time
        value_words=dict(world=dict(grammar='value', p_category=0.3)),
        slow_listeners=dict(listener_lr=0.3, world=dict(p_category=0.3)),
        shapes20=dict(world=dict(n_shapes=20, p_category=0.3)),
        long_nursery=dict(nursery_extra=900, updates=2900, world=dict(p_category=0.3)),
    ),
    DRIFT=dict(                                             # what makes the lexicon change once the adults leave? (baseline world)
        baseline=dict(),
        no_symbol_cost=dict(symbol_cost=0.0),
        no_speaker_entropy=dict(ent_speak=0.0),
        slow_listeners=dict(listener_lr=0.3),
        slow_speakers=dict(lr=1e-4, listener_lr=3.0),
        no_wrong_cost=dict(wrong_cost=0.0),
        no_adv_norm=dict(norm_adv=False),
        imagined_map=dict(world=dict(sees_map=True, odd1=0.6, speaker_map='imagined')),   # compare with E1 C_minimal (real map)
        adults_stay_10=dict(adult_floor=0.1),           # not a fix (the language is then kept by us): a measure of how little teaching holds it
    ),
    E2=dict(                                                # two-part kinds need a longer nursery: speakers must know them at the handover
        compose=dict(**TWO, world=dict(two_part=0.5)),
        coin=dict(**TWO, world=dict(two_part=0.5, freq_share=0.15)),
        coin_cost=dict(**TWO, symbol_cost=0.05, world=dict(two_part=0.5, freq_share=0.15)),
        coin_control=dict(**TWO, symbol_cost=0.05, world=dict(two_part=0.5)),
    ),
    E3=dict(                                                # the one-part world: persistence does not need two-part kinds
        no_turnover=dict(agents=6, updates=LIFE['updates']),
        turnover=dict(**LIFE),
        bottleneck=dict(**LIFE, bottleneck=0.5),
        paid=dict(**LIFE, bottleneck=0.5, paid=True),
        no_nursery_foils=dict(**LIFE, bottleneck=0.5, world=dict(odd0=0.0)),
        nursery_foils=dict(**LIFE, bottleneck=0.5, paid=True, nursery_foils=True),
        elders=dict(**LIFE, bottleneck=0.5, paid=True, imitate_life=0.2),
    ),
    E4=dict(
        relation=dict(world=dict(p_relation=0.3)),
        number=dict(world=dict(number=0.3)),
        new_noun=dict(new_noun_at=1600, naming_len=100, world=dict(n_shapes=11, new_noun=True)),
    ),
    E5=dict(
        holistic=dict(**LIFE, adults='holistic', bottleneck=0.5, paid=True, nursery_foils=True),
        no_adults=dict(**LIFE, adults='none', bottleneck=0.5, paid=True, nursery_foils=True),
        holistic_no_bottleneck=dict(**LIFE, adults='holistic', paid=True, nursery_foils=True),
        holistic_no_foils=dict(**LIFE, adults='holistic', bottleneck=0.5, paid=True, world=dict(odd0=0.0)),
    ),
)
M1B = dict(**TWO, world=dict(two_part=0.5, sees_map=True, odd1=0.6))     # E2_v2 compose's world (base minimal)
EXPERIMENTS['M1B'] = dict(                                  # the thinking speaker (plan_experiments.md M1b); compare with E2_v2 compose
    baseline=dict(M1B),                                     # E2_v2 compose again, now with the thinking speaker measured
    think=dict(M1B, think='think'),
    think_habit=dict(M1B, think='think', habit=1.0),
    think_habit_bonus=dict(M1B, think='think', habit=1.0, bonus=0.5),
    bonus_only=dict(M1B, bonus=0.5),
    random_phrase=dict(M1B, think='random_phrase', habit=1.0),
    samples_only=dict(M1B, think='samples_only', habit=1.0),
)
# M1c, the new noun in use (plan_experiments.md): E4 new_noun's world (base minimal), 800 updates longer.  The late noun's
# 12 one-part variants are split 6 met / 6 never met; `noun_use_at` lets the met ones appear after the naming.
M1C_W = dict(n_shapes=11, new_noun=True, noun_met=2, sees_map=True, odd1=0.6)
M1C = dict(updates=3200, new_noun_at=1600, naming_len=100)
M1C_T = dict(think='think', habit=1.0, think_open=True)
EXPERIMENTS['M1C'] = dict(
    as_e4=dict(M1C, world=dict(M1C_W)),                                                    # where we are
    use=dict(M1C, **M1C_T, noun_use_at=1700, world=dict(M1C_W)),                             # is use alone enough?
    use_lookalikes=dict(M1C, **M1C_T, noun_use_at=1700, world=dict(M1C_W, shape_foils=3)),   # the design
    use_lookalikes_plain=dict(M1C, noun_use_at=1700, world=dict(M1C_W, shape_foils=3)),    # is thinking needed?
    lookalikes_only=dict(M1C, **M1C_T, world=dict(M1C_W, shape_foils=3)),                    # do lookalikes alone make the rule general?
)
# M1d, a stream of late nouns (plan_experiments.md): 8 founding nouns, 6 arriving 400 updates apart from 1,600; each is
# named (100), then modelled by the adults (100), then used (200).  The measure is each noun's arrival test.
M1D_W = dict(n_shapes=14, sees_map=True, odd1=0.6, shape_foils=3)
M1D = dict(updates=4000, new_noun_at=1600, naming_len=100, noun_cycle=400, noun_model_len=100)
EXPERIMENTS['M1D'] = dict(
    stream=dict(M1D, **M1C_T, world=dict(M1D_W, late_nouns=6)),                             # the design
    late_single=dict(M1D, **M1C_T, new_noun_at=3600, world=dict(M1D_W, late_nouns=1)),      # only the sixth is late: is it the stream?
    stream_plain=dict(M1D, world=dict(M1D_W, late_nouns=6)),                                # is thinking needed?
    stream_no_model=dict(M1D, **M1C_T, model_share=0.0, world=dict(M1D_W, late_nouns=6)),   # is the modelling needed?
)
USES_BASE = ('E2', 'E3', 'E4', 'E5', 'DRIFT')
NOT_WITH = {('DRIFT', 'imagined_map'): ('category', 'both')}     # the imagined map is defined for kind requests only

# M1e: the listener's reader.  M1D `stream` (reader 'last') is the baseline; nothing else differs.
EXPERIMENTS['M1E'] = dict(
    stream_attention=dict(M1D, **M1C_T, world=dict(M1D_W, late_nouns=6, reader='attention')),
    stream_pair=dict(M1D, **M1C_T, world=dict(M1D_W, late_nouns=6, reader='pair_sum')))
# M1f: meaning as recollection (recall.py).  Baselines: M1D `stream`, M1E `stream_attention` and `stream_pair`.
# A small, sampled memory (revised 8 Dec 22:40, after a first launch with the whole store, half-life 500, lost
# unseen variants: a store that holds every combination met makes "never met together" a perfect cue).  Each
# listener plays about 820 episodes an update; keeping 1.5% with a half-life of 20 updates holds about 355
# remembered episodes: a noun brings back about 46, a pair such as (colour, red) about 7 (simulated with the
# adults' messages).  Each modifier is trained on about 5 of the 8 founding shapes, so in `memory` a trained
# combination is missing from the store 24% of the time (an unseen one always); in `memory_small` (0.5%, about
# 115 remembered, 15 per noun) 67% of the time.  The two sizes are the declared condition.
M1F_MEM = dict(recall_half_life=20, recall_keep=0.015)
EXPERIMENTS['M1F'] = dict(
    memory=dict(M1D, **M1C_T, **M1F_MEM, world=dict(M1D_W, late_nouns=6, reader='memory')),
    memory_small=dict(M1D, **M1C_T, recall_half_life=20, recall_keep=0.005, world=dict(M1D_W, late_nouns=6, reader='memory')),
    memory_raw=dict(M1D, **M1C_T, **M1F_MEM, world=dict(M1D_W, late_nouns=6, reader='memory_raw')),   # can weights take the meanings back?
    memory_long=dict(M1D, **M1C_T, world=dict(M1D_W, late_nouns=6, reader='memory')))     # the first launch: the whole store (stopped at 1,100)
# 9 Dec relaunch (the first runs stopped with the session at ~2,200 and ~2,000): the same, with the cheaper thought.
# Checking the speaker's likeliest 64 phrases matched the full thought on old and new nouns (scratch cheap_thought).
EXPERIMENTS['M1F2'] = dict(
    memory=dict(EXPERIMENTS['M1F']['memory'], think_top=64),
    memory_small=dict(EXPERIMENTS['M1F']['memory_small'], think_top=64))


def make(experiment, condition, seed, base='none', overrides=None):
    """The TrainCfg of one run."""
    if experiment not in EXPERIMENTS: raise KeyError(f'unknown experiment {experiment}; have {sorted(EXPERIMENTS)}')
    if condition not in EXPERIMENTS[experiment]: raise KeyError(f'{experiment} has conditions {sorted(EXPERIMENTS[experiment])}')
    if base in NOT_WITH.get((experiment, condition), ()): raise ValueError(f'{experiment} {condition} cannot run on base {base}')
    spec = dict(EXPERIMENTS[experiment][condition]); w = dict(BASES[base]) if experiment in USES_BASE else {}
    w.update(spec.pop('world', {}))
    spec.update(overrides or {})
    cfg = TrainCfg(world=WorldCfg(**w), seed=seed, **spec)
    cfg.validate()
    return cfg
# 9 Dec: M1g, the memory speaker.  Saved M1F2 agents at arrival: with the speaker's own weights out of the thought
# (think_beta=0, every phrase checked) the thought says the new noun 0.84-0.90 (was 0.57-0.66) and is understood
# 0.93-0.96 (was 0.68-0.74).  no_prior: thinking as in M1F2 but the weights have no vote.  memory_speaker: every own
# message is the phrase the speaker's memory listener judges best (the network only proposes 17 candidates and learns
# by habit).  Both: thought phrases up to 3 symbols (the adults' longest), to keep the full check affordable.
M1G_T = dict(think_beta=0.0, think_top=0, think_len=3)
EXPERIMENTS['M1G'] = dict(
    no_prior=dict(EXPERIMENTS['M1F']['memory'], **M1G_T),
    memory_speaker=dict(EXPERIMENTS['M1F']['memory'], **M1G_T, think_share=1.0, think_chunk=256))   # all ~4,096 episodes think: in chunks (launches 1 and 2 ran out of GPU memory: the network's own proposals grow to 8 symbols)
# M1h: an anchor from memory for the memory speaker (plan_experiments.md M1h).  M1G memory_speaker drifts once the adults
# leave (value words 2.4 of 15 by 1,100): nothing long-lived says what a phrase means.  Each agent also keeps a slow
# store (half-life 500) of what understood words were about, and a thought gains anchor * (sum over feature groups of
# the best lift any of its words gives the target's value in that store; recall.SlowStore).  An unheard pair is
# neutral, the right noun lifts the shape and a borrowed one does not: it should hold the conventions without the network's
# bias against new nouns.
EXPERIMENTS['M1H'] = dict(
    memory_speaker_anchor=dict(EXPERIMENTS['M1G']['memory_speaker'], anchor=0.1))
