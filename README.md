# Dodger: a brain-style agent that learns to dodge balls with local rules only

A camera in a 3D world. Balls fly at it. A small "brain" sees a 32×32 black-and-white
image and learns to dodge, **without backpropagation**: every weight change uses only
signals available at that connection.

## Run

```bash
pip install -r requirements.txt
python train.py --compare            # all four conditions, ~3 min
python train.py --mode learn --gif   # one condition + GIF of what it sees
python train.py --compare --task forage --steps 100000 --window 5000   # harder task, ~10 min
python train.py --task forage --mode learn --gamma 0.99 --trace-decay 0.95  # longer credit
```

Outputs go to `results/`: `hit_rate.png`, `features_*.png` (what the cortex learned),
`curve_*.csv`, `view_*.gif`.

## Architecture (`brain.py`)

| Part | What it does | Learning rule |
|---|---|---|
| Retina | Downsample to 16×16, add ON/OFF change channels | fixed |
| Cortex | 128 sparse units reconstruct the retina (predictive coding) | error × activity |
| World model | Predicts next cortex state from state + own action | delta rule: error × input |
| Critic | Predicts upcoming pain; its surprise = "dopamine" | TD with eligibility traces |
| Actor | Picks one of 5 moves | 3-factor: pre × post tag, made permanent by dopamine |
| Reflex | Optional innate looming escape | hardwired |

Divisive normalization on the cortex output was required: without it the critic blows up.

## Results (60k steps, seed 0)

| Condition | Hit rate |
|---|---|
| random | ~41% |
| learn (local rules only) | 43% → ~10% |
| reflex only | ~3% |
| learn + reflex | ~2% |

Cortex features self-organize into position- and direction-tuned ball detectors.

## Harder task: forage (friend vs foe)

`--task forage`: half the balls are **foes** (solid disk, −1 on hit), half are **food**
(hollow ring, +1 on catch). A looming reflex dodges both, so instinct scores ~0.
Rings and disks are distinguishable on the 16×16 retina from ~10 steps before impact
(z≈5), so the agent has time to see the difference and act.

Results (100k steps, seed 0, mean of last 5 windows; score = food rate − foe hit rate):

| Condition | Foe hit | Food caught | Score |
|---|---|---|---|
| random | 40% | 39% | −0.01 |
| reflex only | 4% | 3% | −0.01 |
| learn | 53% | 60% | +0.07 (noisy, ±0.1) |
| learn + reflex | 2% | 4% | +0.02 |

**The current brain fails this task.** `learn` mostly learns "approach balls" (both
rates rise above random) with at best weak discrimination; `learn+reflex` can't
override the instinct to flee food. Plots in `results/forage/`.

Likely reasons / things to try:
- Divisive normalization throws away magnitude; a single linear actor on 128 features
  may not separate "ring at position p" from "disk at position p".
- Credit assignment over ~10 steps with trace decay γλ=0.76 is weak (tested below: not the fix).
- Let reward (dopamine) modulate cortex learning so features become value-relevant,
  not just reconstruction-relevant.
- Gate the reflex by a learned "is it food?" signal instead of adding fixed logits.

### Changing credit assignment doesn't help (learn only, no reflex)

`--gamma` / `--trace-decay` sweep, 100k steps; horizon ≈ 1/(1−γλ):

| γ | λ | Horizon | Foe hit | Food caught | Score |
|---|---|---|---|---|---|
| 0.95 | 0.00 | ~1 | 13% | 12% | −0.02 |
| 0.50 | 0.00 | ~1 | 25% | 27% | +0.02 |
| 0.70 | 0.30 | ~1.3 | 25% | 25% | −0.00 |
| 0.80 | 0.50 | ~1.7 | 17% | 19% | +0.02 |
| 0.90 | 0.50 | ~2 | 38% | 40% | +0.02 |
| 0.90 | 0.80 | ~3.6 | 30% | 30% | +0.00 |
| 0.95 | 0.80 | ~4 | 53% | 60% | +0.07 |
| 0.95 | 0.95 | ~10 | 68% | 73% | +0.05 |
| 0.98 | 0.90 | ~8 | 46% | 49% | +0.04 |
| 0.98 | 0.95 | ~14 | 67% | 68% | +0.01 |
| 0.99 | 0.95 | ~17 | 63% | 65% | +0.02 |
| 0.99 | 0.98 | ~30 | 72% | 73% | +0.01 |

γ/λ mostly sets an approach-vs-avoid bias: short horizons make the agent avoid
*all* balls (both rates fall to 12–25%), long ones make it chase all balls (both
rise to ~70%). It never discriminates: every score sits within noise (~±0.05) of zero. The bottleneck is the
representation, not credit assignment: next try reward-modulated cortex learning.

## Node-matrix brain (`matrix_brain.py`, `--brain matrix`)

A different approach: one recurrent spiking network, with reward and pain as node firings.

- **Nodes:** 512 sensory (16×16 brightness + ON change), 256 recurrent hidden, 5 motor,
  10 reward, 10 pain.
- **Per frame:** the frame fires the sensory nodes for one tick, then the network runs
  4 ticks on its own. The motor node that fires most picks the move (none → stay).
- **Reflex:** if ≥6% of the screen is white, the motor node pointing away from the white
  is forced to fire.
- **Reward / pain:** catching food fires the reward nodes; a hit fires the pain nodes.
- **Learning (modulated STDP):** pre fires at tick t−1 and post at t → fading tag
  (post firing minus its target rate, so silence leaves a small negative tag).
  Reward firing turns tags into strengthening, pain into weakening. Thresholds adapt
  to keep each node at a target firing rate.

```bash
python train.py --brain matrix --compare --steps 100000 --window 5000
```

Dodge results (100k steps, seed 0, mean of last 5 windows; `results/matrix_dodge/`):

| Condition | Hit rate |
|---|---|
| random | 40% |
| learn | 33% |
| reflex only | 6% |
| learn + reflex | 10% |

Learning helps a little (40% → 33%), far less than the old brain (→10%). Learning
on top of the reflex makes it slightly *worse*. The pixel→motor maps
(`motor_learn.png`) show a faint correct pattern: "right" is inhibited by pixels on
the right, "down" by pixels below.

What I found while tuning:
- Without centered tags, pain can only weaken, and threshold adaptation cancels it:
  no learning at all.
- Motor nodes fire mostly from noise; pixel input reaches them on only 1 of 4 ticks.
- Dodge has pain but no reward, so the network only learns what *not* to do.

## Opacity brain (`opacity_brain.py`, `--brain opacity`)

Short-term memory = fading node opacity; long-term memory = links formed by snapshots.

- **Nodes:** 512 sensory, 5 motor, 10 reward, 10 pain.
- **Short-term:** a node that fires goes to opacity 1; all opacities fade ×0.95 per tick
  (4 ticks per frame).
- **Recall (long → short):** a firing node raises the opacity of linked nodes by the
  link strength. A node pushed over 0.5 fires too (cascade).
- **Long-term:** when reward nodes fire, snapshot the opacities; each link moves toward
  them, `W_ij += η·a_j·(a_i − W_ij)`. Pain does the same with target `−a_i`, only on
  links into motor nodes.
- **Reward on dodge:** relief, i.e. reward nodes fire when a ball passes without hitting
  (`--relief`, on by default for this brain).
- **Move:** the motor node that recall brightened most this frame; if none, babble a
  random move. The chosen move's node fires, so it's in the next snapshot.

```bash
python train.py --brain opacity --compare --steps 100000 --window 5000
```

Dodge results (100k steps, seed 0, mean of last 5 windows; `results/opacity_dodge/`):

| Condition | Hit rate |
|---|---|
| random | 40% |
| learn | 14% |
| reflex only | 5% |
| learn + reflex | 9% |

Learning works: 40% → ~15% after ~30k steps, better than the spiking matrix brain
(33%) and close to the old backprop-free brain (10%). Frozen after training (no
learning, no exploration) it still gets 20%, versus 49% for random left/right jitter,
so it really reacts to the ball. Seed 1 only started learning at ~95k steps, so it is
not reliable yet.

Fixes it needed:
- Additive snapshots (`a_i·a_j`) saturated every link at the max. Bounded snapshots fixed it.
- Choosing the brightest motor node just repeated the last move (still at opacity ~0.8),
  so the move is now chosen by what recall *adds* this frame.
- A node only fires from recall when recall pushes it over the threshold; otherwise any
  pixel the ball once touched kept re-firing forever.
- Recall into sensory nodes floods the eye with remembered pixels, and snapshots then
  link everything to everything. Off by default (`recall_into_senses`).

Open issues: the recall cascade never actually fires on dodge (motor drive stays
under 0.5), and learning on top of the reflex is still worse than the reflex alone.

### Opacity brain on forage: fails to discriminate

`--task forage` (reward nodes fire on food, pain on foe hits; `results/opacity_forage/`),
100k steps, last 5 windows:

| Variant | Foe hit | Food caught | Score |
|---|---|---|---|
| random | 41% | 39% | −0.01 |
| reflex only | 6% | 5% | −0.01 |
| learn, relief on | 18% | 15% | −0.03 |
| learn + reflex, relief on | 9% | 9% | −0.01 |
| learn, no relief (3 seeds) | 49–63% | 48–62% | −0.01 to −0.04 |
| learn + innate solid/hollow cells (2 seeds, ±relief) | 63–85% | 67–86% | 0 to +0.07 |

With relief it learns "avoid every ball"; without, "approach every ball". It never
tells food from foe. Innate shape cells (`shape_cells=True`: solid = bright pixel with
4 bright neighbours, hollow = dark pixel with 4 bright neighbours) barely help.
Likely cause: a link stores one pixel's average outcome per move, and ring and disk at
the same spot share most pixels, so the averages blur together. The shape cells are also
diluted in the mean over hundreds of firing pixels.

## Growing brain (`grow_brain.py`, `--brain grow`)

Starts with only motor, reward and pain nodes and grows pattern nodes.

- **Input pattern:** current 16×16 brightness (shape) + fading brightness trace (motion).
- **Pattern nodes:** each stores one pattern; opacity = how similar the current input is
  (cosine, lights from 0.8 up), fading ×0.6 per frame otherwise.
- **Growth by novelty:** no node matches ≥0.8 → new node stores the current pattern;
  otherwise the best match nudges toward it. Cap 10,000 nodes.
- **Perception first:** for `--pretrain` steps (default 20k) it only watches (random
  moves, no links).
- **Consequences:** reward/pain snapshots move node→motor links toward ±motor opacity,
  weighted by node opacity. Move = strongest opacity-weighted link drive.

```bash
OMP_NUM_THREADS=1 python train.py --brain grow --task forage --compare --steps 100000 --window 5000
```

**Perception phase alone** (no reward): the winning node is pure food or pure foe
84–89% of the time for scenes with a nearby ball (chance 50%).

**Forage** (100k steps, last 5 windows; `results/grow_forage/`):

| Condition | Foe hit | Food caught | Score |
|---|---|---|---|
| random | 41% | 39% | −0.01 |
| reflex only | 6% | 6% | −0.00 |
| learn | 16% | 27% | **+0.12** |
| learn + reflex | 8% | 20% | **+0.12** |

Seed 1 (last 50k steps): +0.05. First brain to tell food from foe at all, and the
first time learning on top of the reflex beats the reflex alone. Still mostly
"avoid", though: it catches less food than random does.

What mattered:
- Sharp recognition (nodes light only from 0.8 similarity; ring vs disk is ~0.85).
  From 0.5, food and foe nodes cross-lit and their links blended again (+0.02–0.04).
- Faster node fading (0.6 vs 0.8): +0.03 → +0.10.
- At the node cap, only true matches may adapt; otherwise nodes drift into mixtures.
- Pretraining made little difference (+0.02 without vs +0.03–0.04 with, old settings).
- One BLAS thread per process: ~8× faster when running several in parallel.

Dodge (old settings: lights from 0.5, fade 0.8, cap 5000, with relief): 40% → 19%.

Open issues: node count grows without limit (every 2–3-ball scene is a new pattern);
strong avoid bias on forage.

## Patch brain (`patch_brain.py`, `--brain patch`)

Optic lobe → central brain.

- **Patch nodes:** 5×5 patches of the 32×32 frame (every 2 px). Patch types grow by novelty
  (new type if no match ≥0.6) and are shared by every position. ~195 types.
- **Feature nodes:** (patch type, 4×4 region) with fading opacity.
- `--patch-mode direct`: feature nodes → motor links. `--patch-mode scene`: scene nodes
  grown from the feature-opacity pattern → motor links.

**Perception works** (`results/patch/patch_types.png`, `python results/patch/patch_diag.py`
from the repo root): with no reward, it grows hole and ring-arc types that fire
95–100% on food, and solid-fill types that fire mostly on foes (24–30% food; rings
have solid parts too, so these can't be pure).

**Acting fails so far** (forage, 100k steps):
- Direct: locks onto one move (96% "up"), gets pinned at the arena edge, ~88% of
  everything hits. Only the chosen move ever gets credit, so the first move to get
  ahead keeps winning. More exploration (20%) just locks onto another move;
  centred credit (`centered=True`) doesn't help.
- Scene: ≈ random at 50k steps and slow (~25 ms/step); stopped.

## Imagination brain (`imagine_brain.py`, `--brain imagine`)

Recognise → predict reward/pain → imagine moves → act.

- **Perception:** patch layer from `patch_brain`. Feature nodes = (patch type, 14×14
  patch position), fading opacity ×0.6 per frame.
- **Outcome links:** every frame, each feature's links to the reward and pain nodes
  move toward what happened (1 if they fired, else 0), weighted by its opacity. Faded
  earlier features learn to *predict* what follows. No link depends on the move made,
  so no move can lock in.
- **Imagination:** for each move, slide the opacity map as if repeating that move for 4
  frames (built-in shift: 1 cell = 2 px per frame), score = predicted reward − pain,
  best move wins. Imagined maps never grow nodes or change links.
- Perception-only phase (`--pretrain`, 20k steps) first; outcome links already learn there.

```bash
OMP_NUM_THREADS=1 python train.py --brain imagine --task forage --compare --steps 100000 --window 5000
```

Forage (100k steps, last 5 windows; `results/imagine_forage/`):

| Condition | Foe hit | Food caught | Score |
|---|---|---|---|
| random | 41% | 39% | −0.01 |
| reflex only | 6% | 6% | 0.00 |
| learn | 52% | 80% | **+0.28** |
| learn + reflex | 25% | 29% | +0.04 |

Best so far by far (growing brain: +0.12). Right after pretraining it reaches
+0.35–0.45 (food 81–90%), then foe hits creep above random: it learns "approach small
balls" before it can tell them apart (shapes only differ up close). The reflex hurts
here because it fires before imagination and flees food too.

Dodge: 40% → 14% (`eta=0.005`); 8–12% with `eta=0.02`.

Sweep (forage, per 20k steps): `horizon=2` weaker (+0.15); `horizon=6` and seed 1 similar
to the default.

**Is it the world?** Same brain, different worlds (100k steps; first 20k = random moves,
the world's own random baseline; last 20k shown):

| World | Random foe/food | Learned foe/food | Score | Foe hits vs random |
|---|---|---|---|---|
| baseline | 37% / 41% | 52% / 80% | +0.28 | +15 pts |
| slower balls (0.3, spawn every 20) | 27% / 27% | 48% / 88% | +0.40 | +21 pts |
| faster moves (step 0.4) | 20% / 24% | 44% / 79% | +0.35 | +24 pts |
| 64×64 eye (patch settings not rescaled) | 37% / 41% | 46% / 54% | +0.08 | +9 pts |

A bigger reaction window makes it better at catching food, but foe hits stay well
above random in every world. So the foe problem is in the brain, not the world. The
64×64 run is inconclusive: 5×5 patches and the type cap were tuned for 32×32.

### Learned shift (`--shift learned`)

Instead of the built-in slide, each move learns how it moves each patch type: if type k
is lit at p and, after move m, at p+d on the next frame, link K[m,k,d] strengthens
(local co-firing). Imagination spreads the opacity map through the learned kernel 4
times. Implementation: the per-move "value seen through 4 frames" maps are precomputed
with FFTs every 100 steps (2 ms/step; exactly matches the built-in slide for pure shifts).

**It learns the right thing.** Learned mean shift per frame: left/right ±0.55 columns,
up/down ±0.54 rows, stay ≈ 0. Depth-aware without being told: patches of close balls
shift +0.84 cells/frame, far ones +0.41.

| Forage (100k steps) | Foe hit | Food caught | Score |
|---|---|---|---|
| built-in shift | 52% | 80% | +0.28 |
| learned shift, seed 0 | 57% | 92% | +0.35 |
| learned shift, seed 1 | 67% | 89% | +0.22 |

Dodge with learned shift: 40% → 8% at 40–60k steps, 13% at the end.

**The foe problem is in the value, not the shift.** Probing a trained agent with a single
ball straight ahead: a foe is valued *positive* at every distance (z=2.5: foe +0.65,
food +1.81). Each feature learns its outcome on its own, so edge features shared by
rings and disks all learn "reward" (it catches more food than it gets hit), outvoting
the few features that tell them apart.

**Shared error** (`shared_error=True`, Rescorla–Wagner): the lit pattern makes one
prediction and every lit feature is corrected by the same broadcast error. Mixed
(last 20k of 100k steps):

| Variant | Foe hit | Food caught |
|---|---|---|
| learned shift, seed 0 | 45% | 53% |
| learned shift, seed 1 | 9% | 19–27% |
| learned shift, `rw_lr=0.01` | 50% | 54% |
| built-in shift | 18% | 27% |

Seed 1 genuinely discriminates (2–3× more food than foe hits) but mostly by avoiding;
seed 0 doesn't. Not reliable yet.

### Object nodes (`--brain object`)

A second grown layer, "patch of patches" (`ObjectAgent` in `imagine_brain.py`):

- At each lit patch position, the patch types lit in a 7×7-cell window (14×14 px)
  form a vector. Object types grow from these by novelty (cosine < 0.6 → new type,
  cap 300) and are shared across positions. They start growing only after 5k steps,
  once the patch vocabulary has settled.
- Outcome links and the learned shift work on (object type, position).

**Perception:** object types are purer than patch types (85–88% vs 70% weighted;
up to 62% of object types are >90% food or foe, vs 31% of patch types).

```bash
OMP_NUM_THREADS=1 python train.py --brain object --shift learned --shared-error \
    --task forage --compare --steps 100000 --window 5000
```

Forage (100k steps, last 5 windows; `results/object_forage/`):

| Condition | Foe hit | Food caught | Score |
|---|---|---|---|
| random | 41% | 39% | −0.01 |
| reflex only | 6% | 6% | 0.00 |
| learn | 25% | 40% | +0.14 |
| learn + reflex | 12% | 21% | +0.09 |

Sweep, last 20k of 100k steps:

| Variant | Foe hit | Food caught |
|---|---|---|
| objects, independent links, seed 0 / 1 | 64% / 58% | 79% / 80% |
| objects + shared error, seed 0 / 1 | 26% / 28% | 41% / 41% |

**First version that tells food from foe on both seeds:** foe hits well *below* random,
food at random level. The score is lower than "approach everything" (+0.28 to +0.35)
because it catches less food, but it's actually discriminating.

Probe (single ball straight ahead, trained 60k steps): far away (z=4–6) both valued ≈ 0
(they look alike). Close: food at z=1.5 → +0.15, stays to catch it; foe at z=2.5 → −0.03,
moves away. Before (patch features, independent links): a close foe was +0.65.

### Habits (`--brain habit`)

`HabitAgent` in `imagine_brain.py`: "this salient object here → this move" shortcuts on
top of the object brain.

- **Key:** the most salient lit object, i.e. the one with the strongest predicted
  reward or pain, as (object type, 4×4 region). About 4,800 possible keys.
- **Forming:** a decision counts when imagination clearly preferred one move, or when
  it came from a habit. It then waits up to 6 frames: pain → that move's vote −1,
  reward → +1, window passes safely → +0.25. Votes come only from real outcomes.
- **Using:** if the key's top move has ≥3 votes and twice the runner-up, take it
  without imagining. Habit moves are confirmed the same way, so bad habits weaken.

First try, whole-scene keys: scenes almost never repeat (median best match 0.36,
0.1% ≥ 0.9), so no habit ever collected enough votes.

```bash
OMP_NUM_THREADS=1 python train.py --brain habit --shift learned --shared-error --task forage
```

Forage, last 20k of 100k steps:

| Run | Foe hit | Food caught | Moves by habit |
|---|---|---|---|
| no habits, seed 0 | 26% | 41% | 0% |
| habits, seed 0 | 34% | 49% | 23% |
| habits, seed 1 | 26% | 43% | 22% |
| habits, `min_votes=6` | 31% | 43% | 5% |

Habits take over a growing share of decisions (6% → 23% over training) with about the
same score (+0.15 to +0.17). Frozen, no imagination at all (habit moves, otherwise random):
+0.07 to +0.11 vs 0 for random, so habits alone keep some of the discrimination. They
don't save much time: imagination is already cheap (~2 ms/step). Frozen-agent tests are
noisy (20k steps, no exploration) and vary a lot between runs.

Next: commit to food earlier; learn the shift for more than one step at a time.; learn the
view shift from experience instead of building it in (the final goal).

## Known limits / next experiments

- The reflex is too good on `dodge`. `forage` fixes that (see above); other options:
  curving balls, cluttered background, several balls at once.
- The world model is trained but not used yet. Next: feed its prediction to the actor
  (anticipation), or let the agent practice in imagination (Dreamer-style).
- `--curiosity` exists in `Agent` but is off; prediction error as reward may attract
  the agent *toward* balls. Worth testing.
- Single seed only; run several seeds before trusting the numbers.
- Spiking neurons not implemented; units are rate-based.
