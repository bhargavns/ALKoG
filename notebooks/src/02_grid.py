# %% [markdown]
# # ALKoG, part 2: the grid, from scratch
#
# The same community as part 1, but understanding now has to be *acted on*: the listener must walk a 15 x 15 grid
# and pick the object up. This is run E8 (12-13 Dec 2026): 12 agents, no teachers, the full life cycle. A shared
# vocabulary emerged and outlived every founder, exactly as in the pick game.
#
# Read part 1 first: everything about language (the world, the scenes, the speaker, the memory listener, the thought,
# the rewards, the life cycle) is unchanged and is loaded from it below. This notebook adds the grid, the forager, and
# the one design decision that made it work. (`foraging/pick/grid.py`, and the `grid` branch of `foraging/pick/train.py`.)

# %% [markdown]
# ## 1. Objectives, and what the grid adds
#
# Every objective of part 1 holds on the grid (the table there). The grid adds one more:
#
# | Objective | How it is met (implementation) | Result (E8, one seed) |
# |---|---|---|
# | **Language grounded in action.** The listener must turn what it understood into a walk and a pick-up, under time pressure, seeing only 5 x 5 cells. | Each agent has a *forager*: a small recurrent policy that sees its surroundings, knows where it is and the time, and moves or picks up (sec. 3). | Foragers fetch what was chosen 99%+ of the time by update 200. |
# | **Words still emerge from nothing.** | *Decide, then fetch* (sec. 4): the listener chooses; the forager is shown only that choice and is paid for fetching it. Walking is learned as a skill of its own, like reaching; the world's reward for the right object goes to the listener and speaker exactly as in the pick game. | Understanding 0.87 at 1,000, 0.99 at 1,400. Agreement 0.80 at the end. 6 of 8 two-symbol shape names unchanged from 1,500 to 3,560 through a full turnover; one name replaced the way words are, spreading through every age group. |
#
# **The lesson (E8, first build).** In the first version the forager saw the listener's *beliefs* about every object
# and was paid only for the right object. With no language yet, the beliefs said nothing, so foragers learned to grab
# the nearest object. Then what was picked no longer depended on what was said, the speaker's reward was chance
# whatever it said, and no word could ever gain a meaning: 1,525 updates at exactly chance. Separating deciding from
# fetching removed the deadlock. (In the earlier grid runs, G1 and G2, scripted teachers made the listener confident
# from the start, which hid the problem.)
#
# ![The deadlock and the fix](figures/d8_deadlock.png)
#
# **How the grid came to be.** The project started in grid worlds (watchtower, errand, community foraging, describe).
# On 7 December the language work moved to the pick game, because walking was holding the listeners back. Once the
# memory listener and the thinking speaker worked in the pick game, the grid came back (G1, 10 Dec) with a taught
# grammar; G2 passed it on through generations on the grid. E8 is the first time words *emerged* on the grid.

# %%
RUN_DEMO = False
%run -i 01_pick_game.ipynb

# %% [markdown]
# ## 2. The settings of E8
#
# Part 1's settings, with 12 agents (turnover 188: a life of 2,256 updates; every founder replaced by 3,556) and the
# grid's own: objects lie within `radius` cells of the centre, growing from 2 to 6 over the first 400 updates of each
# forager's life (so it learns to fetch before it must search); 60 ticks per episode; entropy bonus 0.01 for walking.

# %%
@dataclass
class GridCfg(Cfg):
    agents: int = 12
    turnover: int = 188
    updates: int = 3560
    grid_ramp: int = 400
    grid_T: int = 60
    ent_act: float = 0.01

# %% [markdown]
# ## 3. The grid and the forager
#
# * A 15 x 15 grid with a wall around it; a 3 x 3 home in the centre; the forager starts at the centre.
# * The scene's 8 objects are placed on random free cells within `radius` (Chebyshev distance) of the centre; never on
#   the wall or the home.
# * The forager sees 5 x 5 cells around itself, in 4 channels: wall, home, object, and the object's **mark** (sec. 4).
#   It also knows its row and column (one-hot) and the time.
# * Actions: up, down, left, right, stay, pick up. Picking up an object ends the episode; so does running out of
#   time (60 ticks).
# * Rewards for the forager: -0.01 per tick alive; +1 for picking up the object its listener chose; minus the wrong
#   cost (the listener's, by age: 0 in the nursery, 0.5 for adults) for picking up any other object or for timing out.
#
# The forager: each cell's 4 channels go through a 1 x 1 convolution (16 features per cell), then with the position
# and time through two layers (128, 64), a GRU cell (128), a policy (6 actions) and a value head. Trained by PPO with
# GAE (gamma 0.99, lambda 0.95), in the same epochs and the same optimizer step as the agent's other networks.

# %%
SIZE, HOME_LO, HOME_HI, START, VIEW = 15, 6, 8, (7, 7), 5
R_TICK = -0.01
UP, DOWN, LEFT, RIGHT, STAY, PICK = range(6)
NACT, NCH, EXTRA = 6, 4, 2 * SIZE + 1
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0], [0, 0]])


class GridForager(nn.Module):
    def __init__(self, core=128, cell=16):
        super().__init__()
        self.cell = nn.Conv2d(NCH, cell, 1)
        self.see = nn.Sequential(nn.Linear(cell * VIEW * VIEW + EXTRA, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.memory = nn.GRUCell(64, core)
        self.policy = nn.Linear(core, NACT)
        self.value = nn.Sequential(nn.Linear(core, 64), nn.Tanh(), nn.Linear(64, 1))
        self.core = core

    def encode(self, view, extra):
        return self.see(torch.cat((torch.relu(self.cell(view)).flatten(1), extra), -1))


def radius_at(age, ramp, lo=2, hi=SIZE // 2 - 1):
    if ramp <= 0: return hi
    return int(round(lo + (hi - lo) * min(1.0, age / ramp)))


class Grid:
    def __init__(self, device, seed=0):
        self.dev = device; self.g = torch.Generator(device=device).manual_seed(2000 + seed)
        o = VIEW // 2; self.o = o
        base = torch.zeros(NCH, SIZE + 2 * o, SIZE + 2 * o, device=device)
        base[0] = 1; base[0, o + 1:o + SIZE - 1, o + 1:o + SIZE - 1] = 0                     # the wall (and beyond)
        base[1, o + HOME_LO:o + HOME_HI + 1, o + HOME_LO:o + HOME_HI + 1] = 1                 # home
        self.base = base
        self.cells = torch.tensor([(r, c) for r in range(1, SIZE - 1) for c in range(1, SIZE - 1)
                                   if not (HOME_LO <= r <= HOME_HI and HOME_LO <= c <= HOME_HI)], device=device)
        self.moves = MOVES.to(device)

    def place(self, B, n, radius):
        """radius [B]: each episode's radius (its listener's forager's age) -> object cells [B, n, 2]."""
        far = (self.cells - SIZE // 2).abs().max(1).values[None, :] > radius[:, None]
        key = torch.rand(B, len(self.cells), generator=self.g, device=self.dev) + 2.0 * far
        return self.cells[key.argsort(1)[:, :n]]

    def full(self, pos_o, mark):
        B, n = mark.shape; o = self.o
        m = self.base.expand(B, -1, -1, -1).clone()
        b = torch.arange(B, device=self.dev)[:, None].expand(B, n)
        m[b, 2, pos_o[..., 0] + o, pos_o[..., 1] + o] = 1; m[b, 3, pos_o[..., 0] + o, pos_o[..., 1] + o] = mark
        return m

    def view(self, full, pos):
        off = torch.arange(VIEW, device=self.dev)
        rr = pos[:, 0, None] + off; cc = pos[:, 1, None] + off
        return full[torch.arange(len(pos), device=self.dev)[:, None, None], :, rr[:, :, None], cc[:, None, :]].permute(0, 3, 1, 2)

    def extra(self, pos, t, T):
        oh = nn.functional.one_hot
        return torch.cat((oh(pos[:, 0], SIZE).float(), oh(pos[:, 1], SIZE).float(), torch.full((len(pos), 1), t / T, device=self.dev)), -1)

    @torch.no_grad()
    def rollout(self, foragers, owner, mark, goal, wrong, radius, T=60):
        """foragers: one per listener (owner [B] says whose episode); mark [B, n] what each forager's map shows on each
        object; goal [B] the object it is paid to pick up; wrong [B] the cost of anything else. Returns the record for
        PPO and picked [B] (-1: nothing)."""
        B, n = mark.shape; d = self.dev; r = torch.arange(B, device=d)
        pos_o = self.place(B, n, radius); full = self.full(pos_o, mark)
        pos = torch.tensor(START, device=d).expand(B, 2).clone()
        done = torch.zeros(B, dtype=torch.bool, device=d); picked = torch.full((B,), -1, dtype=torch.long, device=d)
        h = torch.zeros(B, foragers[0].core, device=d)
        rec = {k: [] for k in ('view', 'extra', 'alive', 'act', 'lp', 'v', 'r')}
        for t in range(T):
            alive = ~done
            vw, ex = self.view(full, pos), self.extra(pos, t, T)
            act = torch.full((B,), STAY, dtype=torch.long, device=d); lp = torch.zeros(B, device=d); v = torch.zeros(B, device=d)
            for m, F in enumerate(foragers):
                sl = owner == m
                h[sl] = F.memory(F.encode(vw[sl], ex[sl]), h[sl])
                dist = Categorical(logits=F.policy(h[sl])); a = dist.sample()
                act[sl] = a; lp[sl] = dist.log_prob(a); v[sl] = F.value(h[sl]).squeeze(-1)
            pos = (pos + self.moves[act] * alive[:, None]).clamp(1, SIZE - 2)
            here = (pos_o == pos[:, None]).all(-1)
            pick = alive & (act == PICK) & here.any(1); slot = here.long().argmax(1)
            picked = torch.where(pick, slot, picked)
            good = pick & (slot == goal); bad = (pick & ~good) | (alive & ~pick & (t == T - 1))
            rew = R_TICK * alive.float() + good.float() - wrong * bad.float()
            for k, x in (('view', vw), ('extra', ex), ('alive', alive.float()), ('act', act), ('lp', lp), ('v', v), ('r', rew)): rec[k].append(x)
            done = done | pick
            if done.all(): break
        rec = {k: torch.stack(x) for k, x in rec.items()}; rec['picked'] = picked
        return rec


def replay(F, d, ix):
    """log-probabilities, entropies and values for episodes ix of a rollout, with gradients."""
    T = d['r'].shape[0]; n = len(ix)
    e = F.encode(d['view'][:, ix].reshape(T * n, *d['view'].shape[2:]), d['extra'][:, ix].reshape(T * n, -1)).view(T, n, -1)
    h = torch.zeros(n, F.core, device=e.device); hs = []
    for t in range(T): h = F.memory(e[t], h); hs.append(h)
    h = torch.stack(hs); dist = Categorical(logits=F.policy(h))
    return dist.log_prob(d['act'][:, ix]), dist.entropy(), F.value(h).squeeze(-1)


def gae(r, v, alive, gamma=0.99, lam=0.95):
    T = r.shape[0]; adv = torch.zeros_like(r); last = torch.zeros_like(r[0])
    for t in reversed(range(T)):
        nv = v[t + 1] * alive[t + 1] if t + 1 < T else torch.zeros_like(v[t])
        na = alive[t + 1] if t + 1 < T else torch.zeros_like(v[t])
        last = (r[t] + gamma * nv - v[t] + gamma * lam * na * last) * alive[t]; adv[t] = last
    return adv

# %% [markdown]
# ## 4. Decide, then fetch
#
# ![The grid: decide, then fetch](figures/d7_grid.png)
#
# This is the whole difference from the pick game, in the `fetch` step of part 1's update (sec. 8 there):
#
# 1. The listener reads the message and **samples its choice**, exactly as in the pick game.
# 2. Its forager's map marks **only the chosen object** (mark 1 on it, 0 on the others), and the forager is paid for
#    picking *that* object up. Walking is a skill learned for its own sake: get what I decided to get.
# 3. What was picked up is what happened in the world: `right = (picked == target)`. The speaker and the listener get
#    the world's reward from it, exactly as in the pick game (`right - wrong * (1 - right) - symbol cost * length`).
# 4. The listener's PPO learns about its **choice**, but only on episodes where the fetch went as chosen
#    (`hit = picked == choice`); a failed walk teaches the listener nothing, like a missed grasp.
# 5. The stores and phrase memories remember what was actually picked up and whether it was right.
#
# A newborn gets a new forager too, and its objects start at radius 2 (the radius goes by the forager's age).
#
# (Stated simplification, as in the repository: the listener's choice uses the whole scene, as if it had looked it
# over; only the forager is limited to 5 x 5 cells.)

# %%
def grid_fetch(com, ep, choice, listeners, owner):
    c, d = com.c, com.d
    age = torch.tensor([com.u - com.birth[j] for j in listeners], device=d)[owner]
    radius = torch.tensor([radius_at(int(a), c.grid_ramp) for a in age.tolist()], device=d)
    wrong = torch.tensor([com.sch.wrong(com.u - com.birth[j]) for j in listeners], device=d, dtype=torch.float)[owner]
    mark = nn.functional.one_hot(choice, c.n_obj).float()                     # only the chosen object is marked
    gd = com.grid.rollout([com.foragers[j] for j in listeners], owner, mark, choice, wrong, radius, T=c.grid_T)
    picked = gd['picked']; hit = picked == choice
    advF = gae(gd['r'], gd['v'], gd['alive']); retF = advF + gd['v']
    for m in range(len(listeners)):
        sl = owner == m; advF[:, sl] = norm(advF[:, sl], gd['alive'][:, sl])
    com.last_grid = dict(fetched=float(hit.float().mean()), nothing=float((picked < 0).float().mean()))

    def forager_loss(j, m, ix):                                                # PPO for listener j's forager
        lpF, entF, vF = replay(com.foragers[j], gd, ix); al = gd['alive'][:, ix]
        return clip_loss(lpF, gd['lp'][:, ix], advF[:, ix], al) - c.ent_act * (entF * al).sum() / al.sum().clamp_min(1) \
            + 0.5 * (((vF - retF[:, ix]) ** 2) * al).sum() / al.sum().clamp_min(1)
    return picked, hit, forager_loss


def new_forager(com, slot):
    com.foragers[slot] = GridForager().to(com.d)
    com.optF[slot] = torch.optim.Adam(com.foragers[slot].parameters(), lr=com.c.lr)


class GridCommunity(Community):
    def __init__(self, c, device=DEVICE):
        super().__init__(c, device, fetch=grid_fetch, on_newborn=new_forager)
        self.foragers = [GridForager().to(device) for _ in range(c.agents)]
        self.optF = [torch.optim.Adam(f.parameters(), lr=c.lr) for f in self.foragers]
        self.grid = Grid(device, c.seed)

# %% [markdown]
# ## 5. Starting training
#
# E8 trained on a GPU (about 10 hours on an RTX 4060 Ti; `python -m foraging.pick.run E8 --seeds 0 --only grid12`).
# Here the grid community is built at full design and trained for 25 updates, to show every piece running: walking,
# choosing, speaking, the life stages. Watch `fetched`: in the real run foragers brought back what was chosen 95% of
# the time by update 100, long before any word meant anything. (`FULL = True` gives the real settings.)

# %%
FULL = False
SMALL_GRID = dict(SMALL, agents=4, B=192, grid_ramp=10, turnover=8)
RUN_GRID_DEMO = globals().get('RUN_GRID_DEMO', True)

if RUN_GRID_DEMO:
    gcfg = GridCfg() if FULL else replace(GridCfg(), **SMALL_GRID)
    gcom = GridCommunity(gcfg)
    t0 = time.time()
    for _ in range(gcfg.updates):
        gcom.step()
        if gcom.u % 5 == 0:
            l = gcom.log[-1]
            print(f"u {gcom.u:4d}  right {l['right']:.2f}  chosen right {l['chosen_right']:.2f}  fetched {gcom.last_grid['fetched']:.2f}  "
                  f"nothing picked {gcom.last_grid['nothing']:.2f}  length {l['length']:.1f}  ages {[gcom.u - b for b in gcom.birth]}  {time.time() - t0:.0f}s")

# %% [markdown]
# ## 6. How we tested language on the grid
#
# All of part 1's tests (sec. 11 there) apply unchanged, because the language is judged on the same battery of scenes,
# without walking. The grid adds three readouts, logged every 25 updates in `train.jsonl`:
#
# * **fetched**: the forager picked up the object its listener chose (walking works);
# * **chosen right**: the listener's own choice was the target (understanding, before walking);
# * **right**: the object picked up was the target (understanding *and* walking). With walking solved, right and
#   chosen right are equal; in the deadlocked build, right sat at 1/8 while chosen right was 0.15-0.19.
#
# One test needed care on the grid: E8's names are two symbols long and share first symbols within families of shapes
# (27-24, 27-26, 27-27), so E7's clash count (first symbols only) reported clashes no agent had. Judge E8 by full phrases
# (`phrases_per_shape`) and by the controlled value-word test.

# %%
def grid_readouts(run_dir, every=500):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, 'train.jsonl')) if '"event"' not in l]
    for r in rows:
        if r['update'] % every == 0 or r['update'] in (100, 200):
            print(f"u {r['update']:5d}  fetched {r.get('fetched', float('nan')):.3f}  chosen right {r.get('chosen_right', float('nan')):.3f}  "
                  f"right {r['right']:.3f}  phrase length {r['length']:.2f}")


E8_DIR = '../results/pick/E8/grid12_s0'
if RUN_GRID_DEMO and os.path.exists(os.path.join(E8_DIR, 'language.jsonl')):
    grid_readouts(E8_DIR)
    log = os.path.join(E8_DIR, 'language.jsonl')
    early, final = battery_from_log(log, 1500), battery_from_log(log)
    for k, v in report(final, make_prototypes(14), earlier=early).items(): print(f'{k}: {v}')
