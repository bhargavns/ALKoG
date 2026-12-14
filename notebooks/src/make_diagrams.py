"""System diagrams for the two notebooks (matplotlib, PNG).  python make_diagrams.py -> ../figures/*.png"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
os.makedirs(OUT, exist_ok=True)
INK, SUB, LINE = '#1f2328', '#57606a', '#8c959f'
BLUE, BLUE_L = '#0969da', '#ddf4ff'
GREEN, GREEN_L = '#1a7f37', '#dafbe1'
ORANGE, ORANGE_L = '#bc4c00', '#fff1e5'
PURPLE, PURPLE_L = '#8250df', '#fbefff'
GREY_L = '#f6f8fa'
RED, RED_L = '#cf222e', '#ffebe9'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, title, body='', fc=GREY_L, ec=LINE, tc=INK, fs=10.5, bfs=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1.2))
    if body:
        ax.text(x + w / 2, y + h - 0.2, title, ha='center', va='top', fontsize=fs, fontweight='bold', color=tc)
        ax.text(x + w / 2, y + h - 0.5, body, ha='center', va='top', fontsize=bfs, color=SUB, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=fs, fontweight='bold', color=tc)


def arrow(ax, x1, y1, x2, y2, label='', color=INK, rad=0.0, fs=8.5, lx=0, ly=0, style='-|>'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=1.3,
                                 connectionstyle=f'arc3,rad={rad}'))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha='center', va='center', fontsize=fs, color=color,
                bbox=dict(fc='white', ec='none', pad=1.2))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', facecolor='white'); plt.close(fig)


# 1. the community loop -------------------------------------------------------------------------------------
fig, ax = canvas(12, 6.2)
ax.text(6, 6.0, 'One update of the community', ha='center', fontsize=13, fontweight='bold', color=INK)
box(ax, 0.3, 3.4, 2.6, 1.7, 'World', 'a scene of 8 objects\nper episode, built for\neach listener\'s age\n(4,096 episodes)', fc=GREY_L)
box(ax, 3.7, 3.4, 2.6, 1.7, 'Speaker', 'one agent (school/adult)\nsees target + scene\nthinks, then says\nup to 8 symbols', fc=BLUE_L, ec=BLUE, tc=BLUE)
box(ax, 7.1, 3.4, 2.6, 1.7, 'Listeners', 'every other agent\nreads with its store,\npicks one object\n(grid: walks, fetches)', fc=GREEN_L, ec=GREEN, tc=GREEN)
box(ax, 9.9, 0.6, 1.9, 1.5, 'Reward', '+1 right\n-0.5 wrong\n-0.02 / symbol', fc=ORANGE_L, ec=ORANGE, tc=ORANGE)
box(ax, 3.7, 0.6, 5.6, 1.5, 'Learning (after each update)', 'PPO for the speaker and the listeners\nhabit: say understood thoughts;  imitation: the young copy adults\n'
    'stores fade and remember 1.5% of understood episodes', fc=PURPLE_L, ec=PURPLE, tc=PURPLE)
box(ax, 0.3, 0.6, 2.6, 1.5, 'Life cycle', 'every 225 updates the\noldest is replaced by\na newborn', fc=GREY_L)
arrow(ax, 2.9, 4.25, 3.7, 4.25, 'target\n+ scene', ly=0.45)
arrow(ax, 6.3, 4.25, 7.1, 4.25, 'message', ly=0.3, color=BLUE)
arrow(ax, 9.7, 4.0, 10.8, 2.1, 'pick', color=GREEN, lx=0.35)
arrow(ax, 9.9, 1.35, 9.3, 1.35, color=ORANGE)
arrow(ax, 3.7, 1.35, 2.9, 1.35, color=PURPLE)
arrow(ax, 1.6, 2.1, 1.6, 3.4)
ax.text(1.75, 2.75, 'ages decide\nwhat each meets', ha='left', va='center', fontsize=8.5)
ax.text(6, 0.15, 'no symbol has a meaning at the start; no teachers; meanings live in each agent\'s memory store',
        ha='center', fontsize=9, color=SUB, style='italic')
save(fig, 'd1_community.png')

# 2. a scene and its foils ----------------------------------------------------------------------------------
fig, ax = canvas(12, 4.6)
ax.text(6, 4.4, 'A scene: the target is "bowl, with a red colour"; every foil forces one detail', ha='center', fontsize=12.5, fontweight='bold')
cards = [('bowl\n+red', 'TARGET', 'the one to pick', BLUE_L, BLUE),
         ('bowl', 'contrast', '"it departs"', GREY_L, LINE),
         ('block\n+red', 'lookalike', 'say the shape', GREEN_L, GREEN),
         ('drum\n+red', 'lookalike', 'say the shape', GREEN_L, GREEN),
         ('cup\n+red', 'lookalike', 'say the shape', GREEN_L, GREEN),
         ('bowl\n+spotted', 'part foil', 'say which part', ORANGE_L, ORANGE),
         ('bowl\n+blue', 'value foil', 'say which value', PURPLE_L, PURPLE),
         ('shape13\n+green', 'other', 'random', GREY_L, LINE)]
for k, (o, role, why, fc, ec) in enumerate(cards):
    x = 0.25 + k * 1.47
    ax.add_patch(FancyBboxPatch((x, 1.3), 1.3, 1.9, boxstyle='round,pad=0.02,rounding_size=0.1', fc=fc, ec=ec, lw=1.6 if k == 0 else 1.1))
    ax.text(x + 0.65, 2.55, o, ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(x + 0.65, 1.62, role, ha='center', va='center', fontsize=8.6, color=ec if ec != LINE else SUB)
    ax.text(x + 0.65, 0.95, why, ha='center', va='center', fontsize=8.2, color=SUB, style='italic')
ax.text(6, 0.35, 'bowl\'s usual form: spike top, white, dotted.  Slots are shuffled; position says nothing.  Foils appear with chance 0.3 '
        '(nursery) to 0.6 (adult).', ha='center', fontsize=8.8, color=SUB)
save(fig, 'd2_scene.png')

# 3. an agent -------------------------------------------------------------------------------------------------
fig, ax = canvas(12, 7.2)
ax.text(6, 7.0, 'One agent', ha='center', fontsize=13, fontweight='bold')
box(ax, 0.3, 4.3, 3.4, 2.2, 'Speaker (network)', 'target features -> MLP\nscene objects -> MLP, summed\nGRU decoder, 28 symbols + STOP\nup to 8 symbols', fc=BLUE_L, ec=BLUE, tc=BLUE)
box(ax, 4.3, 4.3, 3.4, 2.2, 'Thought', 'candidates: greedy + 16 samples\n+ 16 heard phrases\nscore each (next figure)\nsay the best', fc=BLUE_L, ec=BLUE, tc=BLUE)
box(ax, 8.3, 4.3, 3.4, 2.2, 'Phrase memory', 'counts first symbols and\nadjacent pairs of messages\nheard AND understood\n(half-life 500 updates)', fc=GREY_L)
box(ax, 0.3, 0.5, 5.3, 3.1, 'Memory listener', ' ', fc=GREEN_L, ec=GREEN, tc=GREEN)
box(ax, 0.55, 1.75, 2.3, 1.2, 'Store (fast)', 'feature sums per word\nand per word pair\nhalf-life 20, keeps 1.5%', fc='white', ec=GREEN, fs=9.5, bfs=8)
box(ax, 3.05, 1.75, 2.3, 1.2, 'Reader (network)', 'sees only comparisons:\nclose, lift, sharp\nper object, key, group', fc='white', ec=GREEN, fs=9.5, bfs=8)
ax.text(2.95, 1.05, 'no weight belongs to a word or a shape:\nmeanings live in the store, so they can change', ha='center', fontsize=8.6, color=GREEN, style='italic')
arrow(ax, 2.85, 2.35, 3.05, 2.35, color=GREEN)
box(ax, 6.3, 0.5, 2.6, 3.1, 'Slow store', 'the same sums,\nhalf-life 500\n\nno network reads it;\nthe thought asks it:\n"have these words long\nmeant this?"', fc=ORANGE_L, ec=ORANGE, tc=ORANGE)
box(ax, 9.3, 0.5, 2.4, 3.1, 'What persists', 'store: what words meant\nslow store: what they\nhave long meant\nphrase memory: what\nwas said and worked', fc=PURPLE_L, ec=PURPLE, tc=PURPLE)
arrow(ax, 3.7, 5.4, 4.3, 5.4, 'proposes', color=BLUE, ly=0.25)
arrow(ax, 8.3, 5.4, 7.7, 5.4, 'heard\nphrases', ly=0.3)
arrow(ax, 5.2, 4.3, 3.6, 3.6, 'would I\nunderstand it?', color=GREEN, lx=-0.55)
arrow(ax, 6.4, 4.3, 7.3, 3.6, 'fits old\nmeanings?', color=ORANGE, lx=0.5)
save(fig, 'd3_agent.png')

# 4. the thought ------------------------------------------------------------------------------------------------
fig, ax = canvas(12, 4.2)
ax.text(6, 4.0, 'The thought: choosing what to say', ha='center', fontsize=13, fontweight='bold')
box(ax, 0.3, 1.2, 2.6, 2.2, 'Candidates', 'speaker\'s greedy message\n16 speaker samples\n16 heard phrases the\nspeaker finds likeliest', fc=GREY_L)
terms = [('log P(own listener\npicks the target | m)', GREEN_L, GREEN, 'understood?'),
         ('- 0.02 x length(m)', ORANGE_L, ORANGE, 'short?'),
         ('+ 0.1 x slow store\nanchor(m, target)', PURPLE_L, PURPLE, 'the usual words?')]
for k, (t, fc, ec, q) in enumerate(terms):
    x = 3.6 + k * 2.45
    box(ax, x, 1.5, 2.2, 1.6, t, '', fc=fc, ec=ec, tc=ec, fs=9.2)
    ax.text(x + 1.1, 1.2, q, ha='center', fontsize=8.6, color=SUB, style='italic')
    if k: ax.text(x - 0.13, 2.3, '+', ha='center', va='center', fontsize=14, color=INK)
box(ax, 11.0, 1.5, 0.85, 1.6, 'say\nthe\nbest', '', fc=BLUE_L, ec=BLUE, tc=BLUE, fs=9)
arrow(ax, 2.9, 2.3, 3.6, 2.3)
arrow(ax, 10.8, 2.3, 11.0, 2.3, color=BLUE)
ax.text(6, 0.45, 'No gradient flows through the thought.  The speaker learns its understood thoughts through the habit loss.',
        ha='center', fontsize=9, color=SUB)
save(fig, 'd4_thought.png')

# 5. a life and the run --------------------------------------------------------------------------------------
fig, ax = canvas(12, 5.0)
ax.text(6, 4.8, 'A life, and the run', ha='center', fontsize=13, fontweight='bold')
X = lambda a: 0.8 + a / 2250 * 10.4
for a, b, name, fc, ec, notes in ((0, 100, '', BLUE_L, BLUE, ''), (100, 900, 'nursery', BLUE_L, BLUE, 'typical first, then variants\nmistakes free, explore x3\nimitates adults (half the variants)'),
                                   (900, 1300, 'school', GREEN_L, GREEN, 'starts to speak and think\nwrong cost, foils ramp up'),
                                   (1300, 2250, 'adult', ORANGE_L, ORANGE, 'full rules; teaches by speaking\nthen is replaced')):
    ax.add_patch(Rectangle((X(a), 3.2), X(b) - X(a), 0.75, fc=fc, ec=ec, lw=1))
    if name: ax.text((X(a) + X(b)) / 2, 3.57, name, ha='center', va='center', fontsize=10, fontweight='bold', color=ec)
    if notes: ax.text((X(a) + X(b)) / 2, 2.95, notes, ha='center', va='top', fontsize=8.2, color=SUB)
ax.text(X(50), 3.57, 'typ.', ha='center', va='center', fontsize=7.5, color=BLUE)
for a in (0, 900, 1300, 2250): ax.text(X(a), 4.05, str(a), ha='center', fontsize=8, color=SUB)
ax.text(0.4, 3.57, 'age', ha='right', va='center', fontsize=9, color=SUB)
R = lambda u: 0.8 + u / 3550 * 10.4
ax.plot([R(0), R(3550)], [0.9, 0.9], color=INK, lw=1.2)
for u in range(1300, 3550, 225):
    ax.plot([R(u)] * 2, [0.8, 1.0], color=RED, lw=1.4)
for j, u in enumerate(range(1600, 3550, 400)):
    ax.plot(R(u), 1.25, marker='v', color=PURPLE, ms=7)
ax.text(R(1300), 0.12, 'newborn every 225 updates (red)', fontsize=8.5, color=RED)
ax.text(R(1600), 1.5, 'a late shape arrives every 400 (purple)', fontsize=8.5, color=PURPLE)
for u in (0, 900, 1300, 3550): ax.text(R(u), 0.5, str(u), ha='center', fontsize=8, color=SUB)
ax.text(0.4, 0.9, 'run', ha='right', va='center', fontsize=9, color=SUB)
ax.text(11.2, 0.15, 'all founders gone by 3,550', ha='right', fontsize=8.5, color=SUB, style='italic')
save(fig, 'd5_life.png')

# 6. how we got here ---------------------------------------------------------------------------------------------
fig, ax = canvas(12, 6.6)
ax.text(6, 6.45, 'How we got here', ha='center', fontsize=13, fontweight='bold')
steps = [('Oct-Nov', 'Messages matter', 'talking beats silence;\nstructure only when\nthe network supplies\nslots', GREY_L, LINE),
         ('Nov-Dec 3', 'Worlds, pressures', 'foraging, frequency,\ndescribe: words appear,\nnever combine;\nrare things go silent', GREY_L, LINE),
         ('Dec 4-6', 'Prototypes + a life', 'variants of prototypes;\nnursery, school, adults:\na taught grammar\nsurvives', BLUE_L, BLUE),
         ('Dec 7', 'The pick game', 'no walking: listeners\ncompose, speakers do\nnot; the lexicon drifts\nwhen adults leave', BLUE_L, BLUE),
         ('Dec 7-8', 'Think first', 'the speaker checks\ncandidates with its\nown listener:\nspeakers compose', BLUE_L, BLUE),
         ('Dec 8-10', 'Meaning as memory', 'a listener that reads\na store; a slow-store\nanchor: taught words\npersist', GREEN_L, GREEN),
         ('Dec 10-11', 'Grid, generations', 'a taught language\npassed on, on the grid;\na big word cost\nbreaks sharing', GREEN_L, GREEN),
         ('Dec 11', 'No teachers', 'private codes, each\nunderstood anyway:\nprivate lingos are\nnot economical', ORANGE_L, ORANGE),
         ('Dec 12', 'Limits (E7)', 'symbol cost + 10 agents:\none lasting word per\nshape; controls show\nwhich does what', ORANGE_L, ORANGE),
         ('Dec 12-13', 'On the grid (E8)', 'decide, then fetch:\nthe same lasting names;\nvalue words in every\nrun without teachers', PURPLE_L, PURPLE)]
for k, (when, what, lesson, fc, ec) in enumerate(steps):
    col, row = k % 5, k // 5
    x, y = 0.25 + col * 2.36, 3.45 - row * 3.0
    box(ax, x, y, 2.2, 2.45, what, lesson, fc=fc, ec=ec, tc=ec if ec != LINE else INK, fs=9.6, bfs=8.0)
    ax.text(x + 1.1, y + 0.25, when, ha='center', fontsize=8.2, color=SUB, fontweight='bold')
    if col < 4: arrow(ax, x + 2.2, y + 1.2, x + 2.36, y + 1.2)
arrow(ax, 11.6, 3.45, 0.7, 2.9, rad=-0.0, color=LINE)
save(fig, 'd6_history.png')

# 7. the grid ------------------------------------------------------------------------------------------------------
fig, ax = canvas(12, 5.4)
ax.text(6, 5.25, 'The grid: decide, then fetch', ha='center', fontsize=13, fontweight='bold')
s = 0.3; ox, oy = 0.4, 0.5
for r in range(15):
    for c in range(15):
        wall = r in (0, 14) or c in (0, 14); home = 6 <= r <= 8 and 6 <= c <= 8
        ax.add_patch(Rectangle((ox + c * s, oy + (14 - r) * s), s, s, fc='#d0d7de' if wall else (BLUE_L if home else 'white'), ec='#eaeef2', lw=0.5))
objs = [(3, 5), (4, 10), (9, 3), (11, 9), (5, 7), (10, 11), (2, 2), (12, 6)]
for k, (r, c) in enumerate(objs):
    ax.add_patch(plt.Circle((ox + c * s + s / 2, oy + (14 - r) * s + s / 2), s * 0.36, fc=ORANGE if k == 0 else '#8c959f', ec='none'))
fr, fc_ = 4, 6
ax.add_patch(Rectangle((ox + (fc_ - 2) * s, oy + (14 - fr - 2) * s), 5 * s, 5 * s, fc='none', ec=GREEN, lw=2))
ax.add_patch(plt.Circle((ox + fc_ * s + s / 2, oy + (14 - fr) * s + s / 2), s * 0.33, fc=GREEN, ec='none'))
ax.text(ox + 7.5 * s, oy - 0.3, '15 x 15, home in the centre, 60 ticks; the forager (green) sees 5 x 5', ha='center', fontsize=8.3, color=SUB)
box(ax, 5.4, 3.3, 2.7, 1.6, '1. Listener decides', 'reads the message with\nits store; samples a\nchoice (as in the pick game)', fc=GREEN_L, ec=GREEN, tc=GREEN, fs=9.6, bfs=8)
box(ax, 8.9, 3.3, 2.8, 1.6, '2. Forager fetches', 'its map marks only the\nchosen object (orange);\npaid for picking THAT up', fc=GREEN_L, ec=GREEN, tc=GREEN, fs=9.6, bfs=8)
box(ax, 5.4, 0.6, 2.7, 2.0, '3. The world judges', 'right = picked is target\nspeaker + listener get\n+1 / -0.5 / -0.02 per symbol', fc=ORANGE_L, ec=ORANGE, tc=ORANGE, fs=9.6, bfs=8)
box(ax, 8.9, 0.6, 2.8, 2.0, '4. Who learns what', 'listener: its choice, only if\nthe fetch went as chosen\nforager: PPO on its walk\nstores: what was picked', fc=PURPLE_L, ec=PURPLE, tc=PURPLE, fs=9.6, bfs=8)
arrow(ax, 8.1, 4.1, 8.9, 4.1, color=GREEN)
arrow(ax, 10.3, 3.3, 7.6, 2.6, color=ORANGE)
arrow(ax, 8.1, 1.6, 8.9, 1.6, color=PURPLE)
save(fig, 'd7_grid.png')

# 8. the deadlock and its fix -------------------------------------------------------------------------------------
fig, ax = canvas(12, 4.4)
ax.text(6, 4.25, 'Why the first grid build learned nothing, and the fix', ha='center', fontsize=13, fontweight='bold')
ax.text(3, 3.7, 'First build: forager sees beliefs, paid for the right object', ha='center', fontsize=10, color=RED, fontweight='bold')
loop = [(0.4, 2.3, 'no words yet:\nbeliefs say nothing'), (3.1, 2.3, 'forager learns to grab\nthe nearest object'),
        (3.1, 0.5, 'what is picked ignores\nthe message'), (0.4, 0.5, 'speaker paid at chance\nwhatever it says')]
for x, y, t in loop: box(ax, x, y, 2.4, 1.1, t, '', fc=RED_L, ec=RED, tc=RED, fs=8.8)
arrow(ax, 2.8, 2.85, 3.1, 2.85, color=RED); arrow(ax, 4.3, 2.3, 4.3, 1.6, color=RED)
arrow(ax, 3.1, 1.05, 2.8, 1.05, color=RED); arrow(ax, 1.6, 1.6, 1.6, 2.3, color=RED)
ax.text(3, 0.15, '1,525 updates at exactly chance (12.5%)', ha='center', fontsize=8.8, color=RED, style='italic')
ax.text(9, 3.7, 'Fix: decide, then fetch', ha='center', fontsize=10, color=GREEN, fontweight='bold')
fix = [(6.6, 2.3, 'walking learned on its\nown: fetch the choice'), (9.3, 2.3, 'what is picked = what\nthe listener chose'),
       (9.3, 0.5, 'the speaker\'s words\nchange the outcome'), (6.6, 0.5, 'words gain meanings;\nlisteners improve')]
for x, y, t in fix: box(ax, x, y, 2.4, 1.1, t, '', fc=GREEN_L, ec=GREEN, tc=GREEN, fs=8.8)
arrow(ax, 9.0, 2.85, 9.3, 2.85, color=GREEN); arrow(ax, 10.5, 2.3, 10.5, 1.6, color=GREEN)
arrow(ax, 9.3, 1.05, 9.0, 1.05, color=GREEN); arrow(ax, 7.8, 1.6, 7.8, 2.3, color=GREEN)
ax.text(9, 0.15, 'fetched 0.99 by update 200; understood 0.87 at 1,000, 0.99 at 1,400', ha='center', fontsize=8.8, color=GREEN, style='italic')
save(fig, 'd8_deadlock.png')
print('diagrams written to', os.path.abspath(OUT))
