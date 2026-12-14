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
# 10 Dec: G1, the grid (grid.py).  M1H's community (memory listener, thinking speaker with the slow store's anchor), but the
# listener now fetches the object by walking a 15 x 15 grid with a 5 x 5 view.  Two settings change, both chosen offline
# on M1H's saved agents: the cheaper thought (the network's 64 likeliest phrases: on arrival 0.02-0.08 less understood,
# nothing else changed) and a thought word cost of 0.05 (bare noun for typical objects 0.00 -> 1.00, departures
# unchanged).  6,000 updates: after the last naming and modelling (3,700-3,900) the adults never return, so the run
# ends with ~2,100 updates without them (the persistence test, single run).
EXPERIMENTS['G1'] = dict(
    grid_memory=dict(EXPERIMENTS['M1H']['memory_speaker_anchor'], grid=True, think_top=64, think_cost=0.05, updates=6000))
# 10 Dec: G1P, the control for G1's drift.  G1 lost most value words within ~500 updates whenever the adults were away
# (M1H kept 15/15).  G1 changed three things from M1H: the grid, the cheaper thought and the thought word cost.  G1P is
# G1 without the grid, to update 2,000 (which covers the first long adult-free stretch, 1,000-1,600): if the value words
# survive, the grid is the cause; if they collapse, the thought settings are.
EXPERIMENTS['G1P'] = dict(
    pick_memory=dict(EXPERIMENTS['G1']['grid_memory'], grid=False, updates=2000))
# 10 Dec: N1, the newcomer check.  G1's agents drifted into a code of their own after the adults left (value words
# 3-5/15, agreement ~0.5).  Is that code a language that can be passed on?  Carry on from G1's last checkpoint (6,000)
# with slot 0 replaced by a newborn; nothing else changes (the grid, the thought settings).  The newborn learns from
# the four G1 agents alone (it imitates their messages and plays with them); its forager starts at radius 2 by its age.
# 1,500 updates: the newborn is adult at age 1,300 (nursery 900 + school 400).  Read: does the newborn speak the
# elders' code (match to their modal lexicon, plain and thinking), and do the elders understand it (and it them)?
EXPERIMENTS['N1'] = dict(
    newborn=dict(EXPERIMENTS['G1']['grid_memory'], resume='results/pick/G1/grid_memory_s0', newborn_slots=[0], updates=7500))
# 10 Dec: G1Q, which of G1's two thought settings broke the shared phrases?  With G1P (top-64 and cost 0.05, no grid) and
# M1H (full thought, cost 0.001) these make the 2 x 2: full thought with cost 0.05, and top-64 with cost 0.001.
EXPERIMENTS['G1Q'] = dict(
    full_cost=dict(EXPERIMENTS['G1P']['pick_memory'], think_top=0),
    top_nocost=dict(EXPERIMENTS['G1P']['pick_memory'], think_cost=1e-3))
# 10 Dec: G2, generations on the grid.  G1Q: the thought word cost 0.05 broke the shared phrases (agreement 0.58 at 1,400
# with the full thought); the cheaper thought with the old cost (0.001) held them.  So G1 with think_cost 0.001, and a
# life cycle once every noun has arrived (the last naming and modelling end at 3,900): from 4,000 the oldest agent is
# replaced by a newborn every 450 updates (an agent lives 2,250; adult at 1,300).  The founders are gone by 5,800 and by
# 9,000 every agent is a newborn's newborn or later.  Newborns learn from adult agents only (the scripted adults never
# return); a newborn's forager starts at radius 2 by its age.  Known flaw kept: no bare noun for typical objects.
EXPERIMENTS['G2'] = dict(
    generations=dict(EXPERIMENTS['G1']['grid_memory'], think_cost=1e-3, turnover=450, turnover_from=4000, updates=9000))
# 11 Dec: E5M, emergence with today's agents (E5 redone; the old E5 used the plain speaker and found a shared code with
# no reusable words).  G2's community in the pick game (no grid): memory listener, thinking speaker (top-64, word cost
# 0.001) with the slow store's anchor, a life cycle (an agent replaced every 450 updates from 1,300, when the founders
# are adults) and a bottleneck (a newborn's nursery is about every typical kind and half the others).  Nobody ever
# says "shape + part + value":
#   holistic       the first adults say a random 3-symbol name per kind, no shared parts; they also name the late nouns
#   no_adults      no adults at all: the founders start silent, and the late nouns just appear (is a word coined?)
#   holistic_plain the control: holistic without the thought, its phrase memory or the anchor (the old E5's speaker)
# Read: agreement between the agents' spoken phrases; never-met objects understood; whether a symbol stands for a
# shape, a part or a value across kinds, by generation.  9,000 updates: the founders are gone by 3,100.
E5M = dict(EXPERIMENTS['G1P']['pick_memory'], think_cost=1e-3, turnover=450, bottleneck=0.5, updates=9000)
EXPERIMENTS['E5M'] = dict(
    holistic=dict(E5M, adults='holistic'),
    no_adults=dict(E5M, adults='none'),
    holistic_plain=dict(E5M, adults='holistic', think='none', think_share=0.25, think_top=0, think_chunk=0, anchor=0.0,
                        habit=0.0, battery_think=False))
# 11 Dec: B1, the bare noun in training.  Offline (scratch aud_check.py) a thought judged by the other agents' listeners
# (mean log P) with word cost 0.05 said the bare noun for every typical object whose noun was known (G2 agents 1.00, G1Q
# agents 0.90 with one noun not yet learned) and kept the full phrase for departures.  The same cost with the own listener
# looked as good offline but broke the shared phrases in training (G1Q full_cost, G1P).  B1 is G1Q top_nocost with the
# audience and cost 0.05, to 2,000: does agreement hold (>= 0.9) while typical objects get a bare noun?
EXPERIMENTS['B1'] = dict(
    audience=dict(EXPERIMENTS['G1Q']['top_nocost'], think_cost=0.05, think_audience='mean'))
# 11 Dec: E6A, emergence with a price on dialects.  E5M (stopped at ~2,150) showed agents that understand each other (0.93
# on never-met objects in no_adults) while each speaks its own phrases (agreement 0.05-0.11): a listener's store holds every
# dialect, so babbling cost nothing.  Here a thought is scored by how well the OTHER agents' listeners would understand it
# (the mean of their log P, as in B1) instead of the speaker's own: the speaker cannot know who listens, so only a phrase
# everyone gets scores well.  One change from E5M (word cost stays 0.001).
EXPERIMENTS['E6A'] = dict(
    no_adults=dict(EXPERIMENTS['E5M']['no_adults'], think_audience='mean'),
    holistic=dict(EXPERIMENTS['E5M']['holistic'], think_audience='mean'))
# 11 Dec: E6B, emergence with empathy and imitation (foraging/pick/empathy.py).  E6A's audience (the other agents'
# listeners judging a thought) was unnatural and 2-4x slower; stopped.  Here each agent judges a thought with its own
# model of a partner: a copy of its own listener made at adulthood ("the other is like me"), corrected by what partners
# actually pick, used on the partner's view.  The tree's phrases are ranked, and scored, also by how often the agent
# heard each phrase for the target's kind (weight 0.25 on log(1 + count)): say it the way it was said to you.  Word
# cost 0.02 (a short form survives only where the partner model says partners get it), top-16 phrases (speed).
# No adults (the founders start silent); life cycle and bottleneck as E5M; 3,000 updates.  Read: agreement,
# never-met structure by generation, calibration (cal_partner vs cal_self: does the partner model predict partners'
# picks better than the own listener?), bare noun on typical objects, seconds per update.
EXPERIMENTS['E6B'] = dict(
    no_adults=dict(EXPERIMENTS['E5M']['no_adults'], empathy=True, familiar_w=0.25, think_cost=0.02, think_top=16, updates=3000))
# 11 Dec: E6C, empathy towards a specific listener.  E6B's one partner model stood for "a partner" and never parted from
# the agent's own listener (cal_partner = cal_self = 0.996): every partner it met spoke the same code.  Here each agent
# keeps one model per other agent, copied from its own listener at adulthood (and again whenever that slot gets a
# newborn: "a new person, assume they are like me"), corrected only by that agent's picks, and a thought is judged by
# the model of the listener it is for.  Towards a newborn short or rare forms should fail and fuller, commoner phrases
# win; towards an elder short forms should survive.  Scenes: a typical target without the same-shape contrast (half of
# them, contrast 0.5) now has no other object of its shape, so the noun alone is enough there and not in the other half.
# Otherwise E6B.  Read: cal_partner_young / cal_self_young (do models of newborns part from the self?), len_young vs
# len_adult, bare_alone vs bare_contrast (and by listener), newborn match to elders by age (E6B: ~0.6 until age ~1,000),
# agreement, never-met structure, seconds per update.
EXPERIMENTS['E6C'] = dict(
    no_adults=dict(EXPERIMENTS['E6B']['no_adults'], empathy_each=True, partner_from='school',
                   world=dict(EXPERIMENTS['E6B']['no_adults'].get('world', {}), typical_alone=True)))
# 11 Dec, 23:19, E6C restarted (first try stopped at 1,200: results/pick/E6C_v1_stopped1200).  The review found that in
# E6B a newborn understands the elders within ~50 updates, but speaks like them only from age ~1,000: the slow part is
# speaking, which starts at age 900, while models came only at adulthood (1,300).  Now an agent gets its models when it
# starts speaking (partner_from='school').  The battery thinks each episode to one other agent in turn, judged by the
# model of that agent (as in training; before, the battery judged with the own listener, so it could not show what the
# models do), and reports alone_bare_think: the bare noun for typical objects in scenes where the noun alone is enough
# (the lexicon pools always have the same-shape contrast).
# 12 Dec: E7, limited capacity (notes/progress.md, "design E7").  Private codes win the game; people share a code because
# keeping track of everyone's words costs memory and processing.  In E5M the listeners' memories were full of clashes
# (one symbol, different shapes for different speakers) and still understood 0.97: the scene, redundant phrases, a
# network retrained on these scenes every update and a tiny community made confusion free.  Two limits:
#   critical period: at adulthood (1,300) a listener's network stops learning; its store keeps working, so adults still
#     learn words through memory but not new ways of reading tangled memories;
#   10 agents (turnover 225: a life of 2,250 updates; 3,550 updates so that every founder is replaced, 10 newborns).
# No helpers: E5M no_adults (no familiarity, no partner models, thoughts judged by the own listener) with E6B's speed
# settings (top-16, word cost 0.02) and the noun-alone scenes (world.typical_alone).  Compare with E5M no_adults
# (agreement 0.05-0.11).  Read: spoken agreement, community clash_all / clash_elders, right by listener age, newborn
# match by age, never-met structure, alone_bare_think, seconds per update.
EXPERIMENTS['E7'] = dict(
    limits=dict(EXPERIMENTS['E5M']['no_adults'], think_top=16, think_cost=0.02, updates=3550, agents=10, turnover=225,
                critical_period=True, world=dict(EXPERIMENTS['E5M']['no_adults'].get('world', {}), typical_alone=True)))
# 12 Dec: E7 limits gave one shared noun per shape, unchanged from 1,800 to 3,550 through a full turnover; it changed five
# things at once.  Two controls, each removing one limit:
#   no_critical: listeners keep learning all life (the critical period off);
#   five: 5 agents (turnover 450: the same 2,250-update life, the same share of newborns, a full turnover by 3,550).
EXPERIMENTS['E7']['no_critical'] = dict(EXPERIMENTS['E7']['limits'], critical_period=False)
EXPERIMENTS['E7']['five'] = dict(EXPERIMENTS['E7']['limits'], agents=5, turnover=450)
# 12 Dec: E7 controls.  no_critical kept E7's language exactly (one noun per shape, 0 clashes, the same 8 words, stable
# through a full turnover); five gave 1.9-2.25 names per shape and wobbling words.  The agent count matters, the critical
# period does not (the nouns were set before the first freeze).  E8: does it hold on the grid?  E7 no_critical with the
# listener fetching the object on the 15 x 15 grid (G1's grid, radius ramp 2 -> 6 over 400 updates; a newborn's forager
# starts fresh, its radius by its age), 12 agents, turnover 188 (a life of 2,256), 3,560 updates (a full turnover by 3,556).
# The critical period is left out: it changed nothing and the grid does not support it.
EXPERIMENTS['E8'] = dict(
    grid12=dict(EXPERIMENTS['E7']['no_critical'], grid=True, grid_intent=True, agents=12, turnover=188, updates=3560))
# (12 Dec, 22:40: the first E8, without grid_intent, sat at chance for 1,525 updates: the forager learned to grab the nearest
# object since the wordless listener's beliefs said nothing, so the message never mattered.  results/pick/E8/grid12_v1_deadlock.)
# 12 Dec: E7 five agreed 0.87 (E5M no_adults 0.05-0.11, also 5 agents).  Which of E7's other changes closed the gap?
#   cost: the thought's symbol cost back to E5M's 0.001;  top: the thought's candidates back to E5M's 64.
EXPERIMENTS['E7']['five_cost'] = dict(EXPERIMENTS['E7']['five'], think_cost=1e-3)
EXPERIMENTS['E7']['five_top'] = dict(EXPERIMENTS['E7']['five'], think_top=64)
# 13 Dec: E9, too many wholes to name, few parts to learn (notes/progress.md, "design E9"; the user's framing: composition
# wins when the whole is impossible to specify and the parts are easy to generalize).  E7 no_critical had words for 9-10 of
# 15 values: objects departed in one part only (182 wholes, each met thousands of times), so naming wholes was affordable.
#   A: every part departs on its own with probability 0.3 (world.free_parts): 1,750 wholes, 29 parts to learn; 15% of the
#      two- and three-part kinds never met.  The user's two levers: 20 agents (turnover 113: a life of 2,260; a full
#      turnover by 3,560) and a smaller slow store (anchor half-life 250).  4 spare symbols (vocab 32).
#      Lookalikes 2 (slots 2 and 6; slots 3-5 hold a foil per departing part).
E9_WORLD = dict(EXPERIMENTS['E7']['no_critical']['world'], free_parts=True, shape_foils=2, vocab=32)
EXPERIMENTS['E9'] = dict(
    A=dict(EXPERIMENTS['E7']['no_critical'], world=E9_WORLD, agents=20, turnover=113, updates=3560, anchor_half_life=250))
#   B: A with 8 values per part (world.values; the process must start with ALKOG_PICK_NV=8): 7,168 wholes, 38 parts to learn;
#      vocab 40 (one symbol per shape and per value would need 38).
EXPERIMENTS['E9']['B'] = dict(EXPERIMENTS['E9']['A'], world=dict(E9_WORLD, values=8, vocab=40))
# 13 Dec: A_more: A carried on from its last checkpoint (3,560) to 5,560.  At 3,560 agreement was still climbing (0.23 at
#   3,000 -> 0.60) and messages still lengthening (chains forming).  The entropy bonus keeps A's fade (ent_updates); the
#   sixth late noun (due at 3,600) now arrives.  Adam's moments and the phrase trees are not saved and restart.
EXPERIMENTS['E9']['A_more'] = dict(EXPERIMENTS['E9']['A'], resume='results/pick/E9/A_s0', updates=5560, ent_updates=3560)
# 13 Dec: B_more: B carried on the same way (3,560 -> 5,560); needs ALKOG_PICK_NV=8 like B.
EXPERIMENTS['E9']['B_more'] = dict(EXPERIMENTS['E9']['B'], resume='results/pick/E9/B_s0', updates=5560, ent_updates=3560)
# 14 Dec: B_more crashed at 3,775 (CUDA illegal memory access, about a minute after E10 was stopped); carry on from its
#   last checkpoint (3,700) in B_more_crash_u3775.
EXPERIMENTS['E9']['B_more_r'] = dict(EXPERIMENTS['E9']['B_more'], resume='results/pick/E9/B_more_crash_u3775')
# 13 Dec: E10, seeding a real language (arapaho.py).  12 Arapaho nouns (6 animate, tree and rock among them; 6 inanimate)
# with the plural endings the SIGMORPHON 2023 Arapaho data shows (-no', -ho', -ii, -uu, -no).  Objects are typical (no
# departures) and come as one (half) or more than one (two or three); more than one takes the noun's plural ending,
# whatever the number.  The count foil is the same object in the other number, so the ending is needed.  Scripted adults
# speak in the founders' nursery and hand over (100 updates); then a life cycle as E7 no_critical (10 agents, turnover
# 225, every founder replaced by 3,550).  Wug test: rock and shoe are never met as more than one while the adults speak.
# Frequency: woman, cow, song and medicine 3x as common.  Read (plural.py): is the plural marked, with the noun's own
# ending; what the wug nouns get; whether rare nouns' endings regularize over generations.
from .arapaho import N_NOUNS, WEIGHTS, WUG
EXPERIMENTS['E10'] = dict(
    arapaho=dict(EXPERIMENTS['E7']['no_critical'], adults='grammar', new_noun_at=-1, noun_cycle=0,
                 world=dict(EXPERIMENTS['E7']['no_critical']['world'], n_shapes=N_NOUNS, late_nouns=0, dev=0.0, number=0.5, plural=True,
                            grammar='arapaho', typical_alone=False, shape_foils=1, shape_weights=WEIGHTS, held_plural=WUG)))
# 14 Dec: E11, E10 with English nouns (english.py) in place of Arapaho.  Plurals: regular -s (dog, cat, bird), -es (box,
# fox), irregular words of their own (men, children, feet, teeth, mice, geese) and unchanged (sheep).  An irregular plural
# is one symbol, a regular one two: the symbol cost favours keeping "men", the pull to one rule favours "man -s".  Dog,
# man, child and foot 3x as common.  Wug nouns: bird and goose (geese never heard).  Sheep is the same for one and many,
# which the count foil makes ambiguous.  Everything else as E10.  Read with plural.py.
from . import english as _EN
EXPERIMENTS['E11'] = dict(
    english=dict(EXPERIMENTS['E10']['arapaho'], world=dict(EXPERIMENTS['E10']['arapaho']['world'], grammar='english',
                 n_shapes=_EN.N_NOUNS, shape_weights=_EN.WEIGHTS, held_plural=_EN.WUG)))
