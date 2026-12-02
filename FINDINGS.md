# Findings

A record of everything tried so far: eight brains, all learning with local rules only
(no backpropagation), on two tasks. Numbers are from single runs unless seeds are given;
treat differences under ~0.05 as noise.

## Setup

**World** (`world.py`): a camera at z=0 that can slide in x/y (5 moves: stay, left,
right, up, down). Balls spawn at z=15 aimed at the camera (plus noise) and fly toward
it. The camera sees a 32×32 black-and-white image.

**Tasks**
- **Dodge:** every ball is a foe. Hit = pain. Metric: hit rate (random ≈ 40%).
- **Forage** (`--task forage`): half the balls are foes (solid disks, −1 on hit), half
  are food (hollow rings, +1 on catch). Metric: **score = food catch rate − foe hit
  rate** (random ≈ 0). Rings and disks look identical when far away (1–2 px) and only
  become distinguishable within ~10 frames of impact.

**Conditions:** `random`, `reflex` (innate looming escape, no learning), `learn`,
`learn+reflex`. The reflex alone is near-perfect on dodge (3–6% hits) but useless on
forage, because it flees food too. That is why forage was introduced.

## Summary

### Forage (100k steps, end of run)

| Brain | Foe hit | Food caught | Score | Tells food from foe? |
|---|---|---|---|---|
| random | 41% | 39% | −0.01 | no |
| reflex only | 4–6% | 3–6% | ≈ 0 | no |
| `old`: cortex + actor-critic | 53% | 60% | +0.07 | no (approaches everything) |
| `opacity`: fading opacity + snapshots | 16–63% | 15–62% | ≈ 0 | no (all-avoid or all-approach) |
| `grow`: novelty-grown scene nodes | 16% | 27% | +0.12 (seed 1: +0.05) | weakly, mostly by avoiding |
| `patch`: shared patch types → moves | 88% | 88% | ≈ 0 | no (locks onto one move) |
| `imagine`, built-in shift | 52% | 80% | +0.28 | no (foe hits above random) |
| `imagine`, learned shift | 57–67% | 89–92% | +0.22 to +0.35 | no (foe hits above random) |
| **`object`** + learned shift + shared error | **25%** | **40%** | **+0.14** | **yes, both seeds** |
| `habit` (object brain + habits) | 26–34% | 43–49% | +0.15 to +0.17 | yes |
| **`object` + chained value (`--chain 0.9`)** | **34–38%** | **83–86%** | **+0.48 to +0.49** | **yes: chases food, ignores foes** |
| `object` + chained value (`--chain 0.95`) | 34–47% | 87–88% | +0.40 to +0.54 | yes, as above |
| `habit` + chained value (0.9 / 0.95) | 36–54% | 87–90% | +0.37 to +0.54 | yes, as above |
| `object` + delay 3, no chain | 16–22% | 46–48% | +0.26 / +0.29 | yes |
| `object` + local chain 0.9 + delay 3 | 10–14% | 79–81% | +0.67 / +0.69 | yes |
| **`object` + chain 0.9 + delay 3 (current best)** | **9–11%** | **84–87%** | **+0.74 to +0.76 (4 seeds)** | **yes: dodges foes and catches food** |
| `backprop` baseline: DQN conv net, 302k weights (not local) | 10–13% | 80–86% | +0.69 to +0.73 (3 seeds) | yes |

The highest score (+0.35) comes from "approach every ball", which catches most food
but walks into foes more than random does. The object brain is the first that really
discriminates: foe hits well below random, food at random level. Chained value
(section 9) lifted food catching to 83–90%, and the outcome delay (section 10)
then brought foe hits down to 9–11%: the brain now dodges foes *and* catches food.

### Dodge (100k steps unless noted)

| Brain | Hit rate |
|---|---|
| random | 40% |
| reflex only | 3–6% |
| `old` (60k steps) | 10% |
| `matrix`: spiking network + modulated STDP | 33% |
| `opacity` | 14% |
| `grow` (earlier settings) | 19% |
| `imagine`, built-in shift | 14% (8–12% with `eta=0.02`) |
| `imagine`, learned shift | 13% (8% at 40–60k steps) |

## Key lessons

1. **Recognition needs a hierarchy of shared parts.** Raw pixels, or whole-scene
   patterns, can't separate a ring from a disk at the same spot: they share most
   pixels, and every multi-ball scene is a new pattern. What worked: 5×5 patch types
   shared across positions, then object types grown from local patch-type
   combinations. Patch types reach ~70% food/foe purity and object types 85–88%,
   with no reward at all.
2. **"Repeat what you just did when reward comes" locks in.** Every brain that credited
   the most recent move (old actor, matrix, opacity, grow, patch-direct) drifted into
   one blanket behaviour: avoid all, approach all, or one fixed move. Separating
   *what is it* (features → reward/pain links, independent of the move) from *what to
   do* (imagine each move, pick the best) removed lock-in completely.
3. **Feature links need a shared error.** When each feature learns its outcome on its
   own, features common to food and foe (edges) all learn "reward" and outvote the few
   that tell them apart: a foe straight ahead was valued +0.65. One prediction from
   the whole lit pattern, corrected by one broadcast error (Rescorla–Wagner), moves
   credit onto the distinguishing features. Combined with object nodes, it made a
   close foe negative and a close food positive.
4. **How a move shifts the view can be learned locally, and depth comes for free.**
   Co-firing ("type k at p, then at p+d after move m") learned the right direction for
   every move. Close-ball patches learned twice the shift of far ones (0.84 vs 0.41
   cells/frame) without being told about depth.
5. **Bounded, sparse memory updates.** Several failures were runaway memories:
   additive snapshots saturating every link, recalled pixels flooding the eye, nodes
   drifting into mixtures at the cap. Bounded updates (move toward a target), sharp
   recognition thresholds and "only true matches adapt" fixed them.
6. **Longer credit assignment isn't the fix.** On the old brain, γ/λ only set a global
   approach-vs-avoid bias; no setting produced discrimination.
7. **Learning first, then acting, helped only once acting was right.** A perception-only
   phase made little difference in the grow brain, but in the imagination brains
   outcome links and the shift could already learn while watching.
   The object brain doesn't need it at all: acting from step 0 gives the same final
   score, 20k steps sooner (section 17).
8. **The world isn't the bottleneck.** Slower balls or faster movement raised food
   catching but not foe avoidance; the foe problem was in the value (lesson 3).
9. **Behaviour was limited by time, not by size.** With good recognition, the brain
   still valued far balls at ≈ 0, because reward only reached features seen in the
   last few frames. The brain already had ~59k (object type, position) nodes, so
   adding nodes would not help. Letting each frame learn from the next frame's own
   prediction (local TD) carried value about 5 frames further back and tripled the
   score. Unlike γ/λ on the old brain (lesson 6), it works here because the values
   sit on features that already tell food from foe.
10. **Link outcomes to the moment they could still be told apart.** At contact a ring
    is wider than the view and looks like a disk, so every catch taught "solid and
    close = reward" and close foes netted positive. Linking each outcome to the view
    3 frames earlier (when the types still differ and a dodge is still possible) cut
    foe hits from ~35% to ~10%. Diagnosing this took separate reward/pain probes: the
    net value hid that a close foe predicted reward as strongly as pain.

## Details by brain

### 1. Old brain: cortex + actor-critic (`brain.py`)

| Part | What it does | Learning rule |
|---|---|---|
| Retina | Downsample to 16×16, add ON/OFF change channels | fixed |
| Cortex | 128 sparse units reconstruct the retina (predictive coding) | error × activity |
| World model | Predicts next cortex state from state + own action | delta rule |
| Critic | Predicts upcoming pain; its surprise = "dopamine" | TD with eligibility traces |
| Actor | Picks one of 5 moves | pre × post tag, made permanent by dopamine |
| Reflex | Optional innate looming escape | hardwired |

- **Dodge (60k steps):** 43% → ~10%. Cortex features self-organise into position- and
  direction-tuned ball detectors. Divisive normalisation of the cortex output was
  required, or the critic blew up.
- **Forage:** 53% foe / 60% food (+0.07, noisy). It learns "approach balls".
- **γ/λ sweep** (12 settings, credit horizon ~1 to ~30 frames): short horizons avoid
  all balls (12–25% both), long ones chase all (~70% both). Every score is within
  ±0.05 of zero.

### 2. Node-matrix brain: spiking network (`matrix_brain.py`)

512 sensory, 256 recurrent hidden, 5 motor, 10 reward and 10 pain nodes. Each frame fires
the sensory nodes once, then the network runs 4 ticks. Learning is reward-modulated
STDP: pre→post firing leaves a fading tag, which reward-node firing strengthens and
pain-node firing weakens.

- **Dodge:** learn 33%, reflex 6%, learn + reflex 10% (worse than the reflex alone).
- Without centred tags (post firing minus its target rate), pain could only weaken
  links and threshold adaptation cancelled it: no learning at all.
- Motor nodes fired mostly from noise; pixel input reached them on 1 of 4 ticks.

### 3. Opacity brain (`opacity_brain.py`)

Fading node opacity = short-term memory. Links formed by snapshots at reward/pain =
long-term memory. A firing node raises its linked nodes' opacity (recall).

- **Dodge:** 40% → 14%. Frozen after training it still gets 20%, vs 49% for random
  left/right jitter, so it reacts to the ball.
- **Forage:** no discrimination. With relief reward (a ball passing counts as reward)
  it avoids everything; without, it approaches everything. Innate solid/hollow
  detector cells barely helped.
- **Fixes it needed:**
  - Bounded snapshots, because additive ones saturated every link.
  - Choose the move by what recall *adds*; the last move's lingering opacity otherwise
    repeated it forever.
  - A node fires from recall only when recall pushes it over the threshold.
  - No recall into sensory nodes, which flooded the eye.

### 4. Growing brain (`grow_brain.py`)

Starts with only motor, reward and pain nodes and grows pattern nodes by novelty
(whole-scene patterns: brightness + motion trace). Each node's opacity = similarity to
the current input. A perception-only phase comes first.

- **Perception alone:** the best-matching node is purely food or purely foe 84–89% of
  the time (chance 50%).
- **Forage:** +0.12 (seed 1: +0.05). First brain to discriminate at all, and the first
  time learning on top of the reflex beat the reflex alone. Still mostly avoiding.
- **What mattered:**
  - Sharp recognition, lighting from 0.8 similarity, since a ring vs a disk is ~0.85.
  - Faster node fading.
  - Only true matches adapt once the node cap is reached.
- **Problem:** unbounded growth. Every 2–3-ball scene is a new pattern (10k cap hit).

### 5. Patch brain (`patch_brain.py`)

5×5 patch types of the 32×32 frame, grown by novelty and shared across positions (~195
types). Feature nodes = (patch type, region).

- **Perception works:** hole and ring-arc types fire 95–100% on food, solid fills
  70–76% on foes.
- **Acting fails:**
  - Direct feature → move links lock onto one move (96% "up"), pinned at the arena
    edge with 88% hits.
  - A scene-node layer on top was ≈ random and slow.

### 6. Imagination brain (`imagine_brain.py`, `ImagineAgent`)

Recognise → predict reward/pain → imagine moves → act.

- **Outcome links:** each (patch type, position) feature predicts reward and pain,
  learned every frame from what really happened, weighted by its fading opacity. Faded
  earlier features learn to predict what follows. No link depends on the move made.
- **Imagination:** for each move, shift the opacity map 4 frames ahead and score
  predicted reward − pain. Imagined views never grow nodes or change links.

**Built-in shift:**
- **Forage:** +0.28 (52% foe / 80% food). It peaks at +0.35–0.45 right after the
  watching phase, then foe hits creep above random.
- **Dodge:** 14%.

**World variants** (same brain): slower balls +0.40, faster moves +0.35, 64×64 eye +0.08
(patch settings not rescaled). Food catching improves with more time, but foe hits stay
above random in every world.

**Learned shift** (`--shift learned`):
- **What it learned:** each move learns a displacement kernel per patch type from
  co-firing (left/right ±0.55 columns, up/down ±0.54 rows, stay ≈ 0). It's
  depth-aware: close-ball patches shift 0.84 cells/frame, far ones 0.41.
- **Speed:** imagination uses FFT-precomputed lookahead maps (2 ms/step, exact).
- **Forage:** +0.35 / +0.22 (2 seeds).
- **Dodge:** 13% (8% at 40–60k steps).

**Probe:** a single foe straight ahead was valued *positive* at every distance (close:
foe +0.65, food +1.81). This led to the shared error (lesson 3). Shared error on patch
features alone was mixed: seed 1 discriminated (9% foe / 19–27% food), seed 0 didn't.

### 7. Object brain (`ObjectAgent`)

A second grown layer ("patch of patches"): the patch types lit in a 14×14 px window
form a vector, and object types grow from these by novelty (cap 300, shared across
positions, starting after 5k steps). Outcome links and the learned shift work on
(object type, position).

- **Perception:** 85–88% purity, vs 70% for patch types.
- **Forage** (learned shift + shared error): learn 25% foe / 40% food (+0.14); learn +
  reflex +0.09. Both seeds discriminate (26–28% foe / 41% food).
- **Independent links instead of shared error:** back to approaching everything (58–64% foe).
- **Probe:** close food +0.15 (stays to catch it), close foe −0.03 (moves away). Far
  away both ≈ 0, which is honest, since they look the same.

### 8. Habits (`HabitAgent`)

Shortcuts of the form "this salient object here → this move", on top of the object brain.

- **Key:** the lit object with the strongest predicted reward or pain, as (object type,
  4×4 region).
- **Forming:** a clear imagined decision (or a habit move) waits up to 6 frames:
  - pain → vote −1
  - reward → +1
  - nothing bad → +0.25

  Votes come only from real outcomes.
- **Using:** ≥3 votes and twice the runner-up → act without imagining.
- **Whole-scene keys failed:** scenes almost never repeat (median best match 0.36), so
  no habit ever collected votes.
- **Forage:**
  - Habits grow to ~22–23% of decisions with about the same score (+0.15 to +0.17).
  - Frozen with imagination off, habits alone score +0.07 to +0.11, so they absorbed
    some of the discrimination.
  - Little time saved, since imagination is already cheap.

### 9. Chained value (`--chain γ`)

Question: would a bigger brain (fly-sized, ~14k nodes) make behaviour follow good
recognition? No: the object brain already has ~59k (type, position) nodes. The limit
was that reward only reached features seen just before contact (opacity 0.6/frame),
so far balls were valued ≈ 0.

- **Rule:** last frame's opacity map learns toward *what happened now + γ × what the
  current pattern predicts*, with the same shared error. The chain is cut on a reward
  or pain frame. Every quantity is local or broadcast.
- **Probe** (value of a lone ball at distance z, object brain, seed 0):

  | z | 14 | 11 | 8 | 5 | 3 | 1.5 |
  |---|---|---|---|---|---|---|
  | food, no chain | 0.00 | 0.00 | −0.01 | 0.00 | 0.00 | +0.10 |
  | food, γ = 0.95 | 0.00 | 0.00 | +0.02 | +0.26 | +0.44 | +0.26 |
  | foe, γ = 0.95 | −0.01 | −0.01 | −0.03 | −0.04 | 0.00 | +0.13 |

- **Forage (100k, 2 seeds):** score +0.13/+0.14 → +0.48/+0.49 (γ 0.9) and
  +0.54/+0.40 (γ 0.95). Food caught 40% → 83–88%; foe hits 25% → 34–47%.
- **Habits add nothing now** (+0.37 to +0.54).
- **Weakness:** foes are valued only slightly negative, and a very close foe even
  slightly positive. The brain chases food and no longer bothers dodging, so foe hits
  rose back to about random.

### 10. Fixing foe value: local chain and outcome delay (`--chain-mode`, `--delay`)

Diagnosis (chain 0.9, separate reward and pain predictions):

- Food and foe light **different object types** at z 2–8 (0% overlap), so it isn't
  recognition.
- In real play, food **never** follows a close foe (0%), and pain follows 30% of the
  time. Yet a close foe predicted reward (+0.19) about as much as pain (+0.17).
- Cause: at z ≲ 1 a ring is wider than the view, so the screen is nearly all white,
  the same as a close disk (19–25% type overlap). Catches outnumber hits, so "solid
  and close" learned net reward, and the chain carried it backwards.

Tried:

- **Local chain** (`--chain-mode local`): separate long-run links that bootstrap only
  from what lights nearby next frame (the same ball), as mean value per lit cell.
  (Sums diverged to ~1e14: an approaching ball lights more cells every frame.) On its
  own: foe hits 29–34%, food 61–69%, score +0.29 to +0.40. Fewer hits, but less food.
- **Outcome delay** (`--delay 3`): link each real outcome to the opacity map from 3
  frames earlier; the chain then runs from there.

| Object brain, forage, 100k | Foe hit | Food | Score |
|---|---|---|---|
| chain 0.9 | 34–38% | 83–86% | +0.48 / +0.49 |
| delay 3, no chain | 16–22% | 46–48% | +0.26 / +0.29 |
| local chain 0.9 + delay 3 | 10–14% | 79–81% | +0.67 / +0.69 |
| **chain 0.9 + delay 3** | **9–11%** | **84–87%** | **+0.74, +0.75, +0.75, +0.76** (seeds 0–3) |

- Both parts are needed: the delay fixes what close balls mean, the chain carries
  value to far balls.
- With delay, a foe at z = 3 is valued −0.12 (was ≈ 0) and food +0.44.
- Once the delay is in, the local chain isn't needed.

### 11. Atari Pong under the Atari 100k protocol (`pong.py`)

A standard benchmark, to compare with other systems: 100k agent steps (400k frames,
frame skip 4), no sticky actions. Score = game return (−21..21). Same eye as the ball
world: the playfield as a 32×32 black-and-white image (ball ≈ 1 px, paddles 1×4 px).
Moves: stay, up, down.

| Agent (seed 0, mean of last 10 training games) | Return |
|---|---|
| random | −20.6 (published −20.7) |
| object / habit / imagine, raw view (with and without chain + delay) | −21.0 |
| object / habit, egocentric view (`--ego`) | −21.0 |
| imagine, egocentric view | −20.0 |
| object, egocentric, no walls (`--ego --no-walls`), delay 1 / 3 | −20.7 / −21.0 |
| **imagine, egocentric, no walls, chain 0.9, delay 3** | **−19.6** (best 5-game window −18.6) |
| hand-coded "move toward the ball" on the same egocentric frames | +10 |

Published Atari 100k Pong scores, final policies: Efficient Rainbow −19.3, CURL −16.5,
DrQ −8.5, SPR −5.9, SimPLe +12.8, EfficientZero +20.1; human 14.6.

- **Raw view fails for a structural reason.** Pong needs the ball *relative to* the
  paddle, but value is a sum over (type, absolute position). With almost only pain
  (we never score), the brain parks the paddle where it was least blamed (bottom, 57%
  of the time).
- **Egocentric view** (frame re-centred on our paddle; fixed, nothing learned) makes
  position mean "relative to me", as in the ball world. The learned shift then gets
  the right direction for up and down.
- **But the walls swamp the ball.** In the ego view the walls move with every paddle
  move and cover far more cells than the 1-px ball. Removing them helped a little:
  longer rallies (83 vs ~120 games in 100k steps), −19.6.
- **The information is there:** a hand-coded tracker scores +10 on the same frames.
- **Motion channel and longer imagination** (`--motion`: patches also see pixels that
  just turned on/off; `--horizon 16`): all −21.0 (imagine and object brains).
- **Diagnosis** (imagine brain, ego view, no walls, 60k steps):
  - The value map is right: a ball reaching our edge above or below the paddle is
    pain (−0.2 to −0.7); level with the paddle ≈ 0.
  - Mid-court values are flat (+0.01 to +0.06, whatever the row), so the decision only
    becomes clear in the last ~3 steps, too late to reach the ball.
  - Imagination can't bring the ball forward: the ball moves ~0.8 px/step, less than
    the 2-px patch stride, so step to step it changes *type* in the same cell instead
    of moving to a new cell. The learned shift (same type, new position) therefore
    learns zero sideways drift for every ball type, with or without motion.
  - Decisions lean the right way but weakly: ball below → down 77%; ball above → up
    only 27% (stay 60%).
- **Type transitions** (`--shift transitions`): learn "type k at p → type k′ at p+d
  after move m" from co-firing (reach ±2 cells); imagination runs the value map
  backwards through the normalised transitions. This sees sub-cell motion and
  growing balls.

  | Ego view, no walls, imagine brain, chain 0.9, delay 3, transitions | Last 10 games | Best 5-game window |
  |---|---|---|
  | motion, horizon 4 (seed 0) | −20.7 | −14.2 (one game −7) |
  | motion, horizon 8 / 16; no motion, horizon 8 | −21.0 / −21.0 / −20.9 | −19.8 |
  | motion, horizon 4, 600 types | −20.6 | −17.0 |
  | motion, horizon 4, shift frozen after watching (seed 0 / seed 1) | −21.0 / **−16.0** | −21 / −17.0 |
  | motion, horizon 4, frozen + 600 types | −21.0 | −21 |

  - **First real learning on Pong:** after the watching phase, moves agree with the
    hand tracker 50–60% of the time (random 33%) and seed 0 reaches −13 over 5k
    steps (games −18, −15, −15, −7).
  - **But it doesn't last:** agreement drifts back to ~0.4 and scores return to −21
    by 60–70k steps on both seeds. Value keeps sinking (total −7 → −16) while move
    scores stay nearly tied (spread 0.002–0.03).
  - Freezing the transitions after watching (to avoid the policy confounding them)
    stopped learning on seed 0 but gave the best end score on seed 1 (−16). The
    differences between settings are within seed noise; one or two seeds are not
    enough on Pong.
- **Normal (third-person) view with type transitions + motion** (imagine and object
  brains, seeds 0 and 1): all −20.9 to −21.0.
  - The paddle parks at the top again (95% of the time; up 37%, down 2%, stay 60%).
  - Probe with hand-made frames (object brain): the value of a ball at our edge barely
    depends on where it is relative to the paddle (differences ~0.01–0.03, noisy).
    The object types do cover ball and paddle together, but the outcome links don't
    pick up the relation strongly enough to steer.
- **Built-in senses.** Like an animal, the agent can feel how hard it was hit and when
  its body touches the ball: graded pain and the return reward are sensory inputs, not a
  teacher. For benchmark tables, though, other Atari 100k agents get only the score, so
  results with these senses are listed separately.
- **Graded outcomes** (`--graded`, a sense: pain intensity): pain scales with how far the ball passed
  our paddle, reward with how far it passed the opponent's: clip((d − 8 px)/60 px,
  0.1, 1). The score below is still the real game return.

  | Graded, transitions + motion, horizon 4 | Last 10 games (s0 / s1) | Steps per game, last 20k |
  |---|---|---|
  | ego view, no walls, imagine brain | −20.1 / −19.8 | ~1430 / ~1540 |
  | normal view, object brain | −21.0 / −21.0 | ~800 |
  | (random) | −20.7 | ~820 |
  | (same ego setup, not graded, s0) | −20.7 | ~1110 |

  - In the ego view, grading made learning steadier: no collapse back to −21, and
    games ~1.8× as long as random (more returns), on both seeds. The return itself
    is still near random: we return more balls but still almost never score.
  - In the normal view it changed nothing: the paddle still parks.
- **Return reward** (`--return-reward 0.3`, a sense: touch): +0.3 whenever our paddle sends
  the ball back, on top of graded outcomes.

  | Graded + return reward | Last 10 games (s0 / s1) | Returns per 10k steps, last 10k (s0 / s1) |
  |---|---|---|
  | ego view, no walls, imagine brain | −20.0 / −20.3 | 85 / 85 (rising all run) |
  | normal view, object brain | −21.0 / −21.0 | 0 / 6 |
  | (random) | −20.7 | ~32 |

  - Ego view: returns climb steadily to ~2.7× random by 100k steps on both seeds, and
    are still rising, so the brain is learning to hit the ball. Points won don't follow
    yet: scoring needs angled shots the opponent can't reach, and nothing rewards
    those beyond the rare point itself.
  - Normal view: after watching, the paddle parks and returns drop to ~0.
- **Longer run** (500k steps, 4 seeds, ego + graded + return reward 0.3; `results/pong_long/`):

  | Seed | Last 10 games | Best 10-game window | Returns per 10k steps, 100k–500k |
  |---|---|---|---|
  | 0 | −20.4 | −19.3 | 73 |
  | 1 | −20.0 | −17.9 | 78 |
  | 2 | −20.0 | −18.7 | 76 |
  | 3 | −20.7 | −19.0 | 52 |

  - Returns stop rising at ~100k steps and plateau at ~1.6–2.4× random (~32). Game
    return stays flat at −20 to −20.5 in every quarter of the run.
  - So more time doesn't help: the brain learns to get its paddle near the ball, then
    stops. Winning points needs angled shots (hitting with the paddle edge), which
    neither the score nor these senses teach, and the per-type value can't tell an
    edge hit from a centre hit.

- **The forage agent on Pong** (`results/pong_body/`; whole brain, chain 0.9, delay 3,
  learned shift, motion, ego view without walls; 100k steps, seeds 0/1):
  - **Senses:** paddle-at-edge touch (`--body`, the wall sense from section 14). Ball
    contact = food (+0.1). Our point +1, their point −1 (point reward 10× the touch).
  - **Vision fix (`--stride 1`):**
    - In the ego view, everything moves less than one pixel per step: the ball 0.8 px
      sideways and 0.4 px up/down, and a paddle move shifts the view 0.5 px. With
      patches every 2 px the ball changes type in place.
    - After 6k steps of watching, the learned ball drift was 0.07 px/step with 2-px
      patches, against 0.32 with 1-px patches, which also points the right way (true
      0.8).
    - A fading motion trail made it worse (0.04 px/step), because the trail changes a
      patch's type every step.
    - The cost is about 3× slower runs.

  | Patch spacing | Last 10 games (s0 / s1) | Best 10 games | Returns per 10k steps: 20–30k → 40–80k → 90–100k |
  |---|---|---|---|
  | 2 px | −21.0 / −21.0 | −20.4 / −20.0 | 14, 3 → 2–11 → 3–7 |
  | **1 px** | **−20.2 / −20.1** | −19.5 / −19.5 | 18, 18 → 2–21 → **23, 34** |
  | (random) | −20.7 | | ~32 |

  - **Both collapse once acting starts at 20k steps.** Returns drop well below random.
    With 2-px patches they never recover. With 1-px patches they climb back to about
    random by 90–100k steps and are still rising.
  - The vision fix is necessary but not enough within 100k steps. Points stay near
    −20, with single games of −13 and −17.
  - Earlier, the imagine brain with type transitions, graded pain and touch 0.3
    reached 85 returns per 10k, but also −20.

### 12. Top-down feedback: imagining from a cue (`ObjectAgent`, `results/recall/`)

Seeing runs pixels → patch types → object nodes. Recall runs the other way, through
separate feedback synapses learned by co-firing (on by default, `topdown=True`; no
effect on behaviour, ~15% slower):
- object → patch types: `G[o, k, dy, dx]` = how often type k is lit at offset (dy, dx)
  from where object o is lit (running mean);
- patch type → pixels: `Tdown[k]` = mean pixels of the patches type k lit on.

Lighting object nodes alone (`agent.recall(cue)`) runs down to a pixel image.
A cue can be an object, or a value: `cue_value(+1)` = "something good" (the most
valued objects), `cue_value(-1)` = "something bad". `complete(frame, mask)` lets the
objects lit by a partial view fill in the unseen part.

Forage object brain (chain 0.9, delay 3, 100k steps; forage score +0.73/+0.74, as
without feedback), 2 seeds:

| Test | s0 | s1 |
|---|---|---|
| Recall vs what that object really looks like (corr, ~240 objects) | 0.90 | 0.90 |
| … vs what other objects look like | 0.52 | 0.52 |
| Recall picks out its own object among all (rank-1; chance 0.4%) | 28% | 31% |
| "Imagine something good": top 5 objects that are food | 100% | 98% |
| "Imagine something bad": top 5 objects that are food | 4% | 0% |
| Half-hidden ball: hidden pixels filled in / false pixels | 47% / 6% | 49% / 6% |
| … filled-in half closer to its own kind than to the other (food / foe) | 0% / 62% | 0% / 50% |

- Recall from a cue works: each object node recalls its own typical view, and a
  value cue recalls food or foes correctly. It is the brain's first internally driven
  image.
- The images are blurry averages, and completion never restores a ring's hole: a
  hidden half is always filled as solid. Object nodes are local parts, lit wherever
  their bag of patch types matches, not centred on the ball, so what lies around them
  averages over sizes and positions. Sharpening (one type per position) and longer
  settling (feeding the completed image back in) didn't fix it: the hole stayed lost and
  settling overfilled (false pixels 6% → 25–47%).
- Next: object nodes centred on the whole ball (a canonical frame); done in section 13.

### 13. Whole-object nodes, centred on the object (`--brain whole`, `WholeObjectAgent`)

Section 12's part nodes are local and lit wherever their bag of patch types matches,
so what they recall around themselves averages over every size and position. The
fix: nodes for the whole object, in a frame centred on it.

- **Grouping:** lit patches that touch form one group, which is one ball. A ring is
  one connected loop.
- **What it is:** a whole node is matched by the bag of part nodes inside the group
  (parts are ~98% food- or foe-pure) plus a soft code of its size. One whole node
  fires per group, at the group's centre.
- **Uncut views only:** groups that touch the edge of the view are not learned from.
- **Starts late:** the layer starts at 60k steps, after the parts settle
  (`whole_start`). Starting at 5k, with parts still changing, halved ring completion.
- **Feedback, two routes:**
  - whole → patch types, around the centre on the 2-px patch grid;
  - whole → pixels, centred on the object to the pixel, like a fixation.
- **Learning rate:** all feedback synapses learn at a count-based rate (1/n, then 1%),
  so a rarely seen node is still full strength.
- **Behaviour unchanged:** it still runs on the part nodes. Forage +0.73/+0.74,
  identical to `object`.

Forage, 100k steps, 2 seeds (`results/recall/recall_whole_s*.json`), against part
nodes (section 12):

| Test | Part nodes | Whole nodes s0 | Whole nodes s1 |
|---|---|---|---|
| Recall vs the node's real average look (corr) | 0.90 | 0.93 | 0.94 |
| Recall picks out its own node (rank-1) | 28–31% (chance 0.4%) | 55% (chance 1.2%) | 59% |
| "Imagine something good": top 5 that are food | 98–100% | 100% | 100% |
| "Imagine something bad": top 5 that are food | 0–4% | 0% | 0% |
| Half-hidden ball: corr of filled-in half with truth | 0.33–0.34 | 0.80 | 0.79 |
| … hidden pixels filled / false | 47–49% / 6% | 83% / 1.6% | 87% / 2.5% |
| … ring keeps its hole (filled half closer to ring than disk) | 0% | 45% | 48% |
| … disk filled as a disk | 50–62% | 83% | 76% |

- Centring on the whole object is what fixes the shape. A cue now recalls a sharp
  ring or disk, not a blur, and a half-hidden ring is completed as a ring about half
  the time (never before).
- **The pixel route matters.** On the 2-px patch grid, a ring's hole is smaller than
  a patch, and averaging instances at different sub-cell offsets fills it in.
  Through patch types, completion kept the hole only 16–30% of the time, against
  77–80% when the true patch types are drawn back. Feeding back straight to pixels in a
  pixel-centred frame keeps it.
- **How completion works:** every whole node is tried at every pixel centre within ±8
  px of the visible part. The one with the least squared error on the visible pixels
  wins, so predicting pixels that aren't there costs too. It then fills the hidden
  side.
- **Remaining failures:** a thin visible sliver is ambiguous (it can become a ring or
  a disk of any size). A hidden ring half is sometimes drawn partly solid.
- **Matching whole layouts directly** didn't work. Matching on exact patch types at
  each offset (instead of the bag of parts) covered only 15–30% of balls, or merged
  food with foes once loosened. Pruning unused nodes only churned. Identity has to
  come from the parts, and shape from the centred frame.

### 14. Body sense: walls (`--body`, `results/body/`)

Watching the forage video showed hits near walls. The agent can't sense a wall:
pushing into one does nothing and the view doesn't change, so imagination still
expects the move to slide the view and plans dodges into the wall.

- **Senses** (`BallWorld.body()`, not vision):
  - wall touch on each side;
  - the camera position (only used by the optional place code).
- **Emergent version (default `--body`):** the learned view shift (co-firing, section 7)
  is also kept per *context*, i.e. per pattern of active touch nodes. Imagination uses
  the current context's kernel.
  - **Back-off:** a context leans on the general kernel until it has its own
    evidence, per (move, type) blended by n/(n + 20). Without this, kernels of rare
    contexts stayed nearly empty for types that appeared late, and an empty kernel
    reads as "doesn't move". That cost about 7 points of food caught.
  - **What it learns:** nobody tells it what a wall does; it learns it from vision. At
    the left wall, "move left" shifts the view +0.23 to +0.26 cells per frame (+0.60 in
    the open, about 0 for "stay"); the same holds for every wall
    (`kernel_diag.py`).
- **Hand-written version (superseded):** a felt-motion node `Mw[m]`, learned by LMS
  from touch, plus a fixed formula: score = p·(view after m) + (1−p)·(view after
  staying). It worked, but the formula built in that felt motion and view motion are
  the same thing.
- **Body value** (optional, `--body-value`): body nodes join the visual features in
  the one shared value prediction. A body forward model `Kb[m]` (LMS) carries their
  value into imagination.

Forage, `whole --chain 0.9 --delay 3`, 100k steps, mean of the last 5 training
windows:

| Body sense | Seed 0 | Seed 1 | Foe hits | Food |
|---|---|---|---|---|
| none | +0.74 | +0.75 | 9.4% | 84% |
| **per-context learned shift, with back-off (default `--body`)** | **+0.78** | **+0.81** | **5.9–7.4%** | 85–87% |
| per-context learned shift, no back-off | +0.70 | +0.72 | 5.6–6.8% | 77–78% |
| hand-written: felt motion + blend formula | +0.78 | +0.75 | 6.3–7.3% | 83–85% |
| hand-written + touch value | +0.60 | +0.70 | 10–12% | 72–80% |
| hand-written + touch + place value (7 bins per axis) | +0.53 | +0.61 | 25–32% | 84% |

Where the hits happen, for the trained agents with learning on (2 agents × 2 test
worlds × 10k steps; `wall_eval.py`, `wall_eval.jsonl`):

| | Open | Against a wall | In a corner | Score |
|---|---|---|---|---|
| Time spent | 47–73% | 25–44% | 2–10% | |
| Foe hits, no body sense | 8.9% | 16.1% | 26.7% | +0.75 |
| Foe hits, hand-written | 9.0% | 13.2% | 11.6% | +0.78 |
| Foe hits, emergent (no back-off) | 7.1% | 7.6% | 22% | +0.74 |
| **Foe hits, emergent (back-off)** | **8.7%** | **9.4%** | **27%** (15% without one bad test) | **+0.80** |

- **The emergent version is the best overall** (+0.80 vs +0.75) and nearly halves
  wall hits. Corners are not yet fixed:
  - Each corner is its own context, seen only 500–1,500 times in training, and it
    backs off to the general kernel, not to its two walls.
  - In one test world, seed 0 spent 10% of its time in corners and was hit by 23 of 50
    foes there.
  - A generic next step: back off to the sub-contexts (each wall alone) before the
    general kernel.
- **It does not yet avoid walls:** time at walls is unchanged. "Stay off the walls"
  is still not learned (TODO.md).
- **Body value hurts.**
  - Place nodes are always on, so the chained value turns them into "being here is
    good", wherever food happened to be caught. That self-reinforces into a pull to
    one spot: one seed spent 89% of its time against a wall.
  - The place value also absorbs credit that vision should carry. With it removed
    after training, food caught drops to about 61%.
  - Touch-only value is milder but still costs 0.05–0.14. A real wall effect (hits 16%
    vs 9%) is too small next to the noise of a value learned from rare outcomes.
- **Hits are real.** All 1,002 touches checked arrived within the catch radius and were
  in view (at least 20 px) in the last 4 frames. The first video drew balls too small
  and removed the arriving ball on the flash frame (fixed in
  `results/video/forage_video.py`).
- **Hits from the side mostly aren't the eye's fault.** 46 of 47 foe hits were clearly
  identifiable (centre in view, radius at least 3 px) on at least one frame with 4 or
  more frames left to dodge (median 6 such frames).
  - The failure is memory: a foe that slides out of view is forgotten within about 3
    frames (feature opacity fades by 0.6 per frame). It then comes back as an
    ambiguous edge.
  - Object permanence would fix that.

### 15. Grown wall contexts (`--body --ctx-grow`, `results/ctx_grow/`; PLAN step 1)

The hand-made rule "one context per pattern of touched walls" is replaced by growth.

- **Start:** one context. Candidate sense bits: the 4 touch nodes, place bins > 0.5
  (`--place-bins`), and `--ctx-distract N` irrelevant random bits that flip slowly
  (mean run ~200 steps, like a wall stay). Distractors are only a test: they must
  never be chosen.
- **What triggers a split:** the context's own shift kernel predicts the next frame;
  the signed residual of the *mean view shift* (observed minus predicted, averaged
  over lit types) is kept per move, split by each bit's value. A context splits on
  the bit whose on/off residual differs most (Welch t, max over moves and axes) once
  t > 6 (`--ctx-split`) and both halves have 300 steps. The halves start from
  candidate kernels learned all along on their half of the data.
- **First try failed:** splitting on the *gain* in full-kernel prediction error
  (unsplit vs split). The wall effect is one move out of five and is drowned by ball
  motion: touch bits gained ~0%, distractors lost ~1%, and early non-stationarity
  (object types still growing) let a slowly flipping distractor win the first split.
  The signed residual is what "error that correlates with a node" means: at the left
  wall, "move left" is always over-predicted.
- **Separation** (40k-step diagnostic, no splits): touch t = 10–14; distractors
  ≤ 3; place bins ≤ 8 (only the edge bins, which overlap a wall).

Forage, `whole --shift learned --shared-error --chain 0.9 --delay 3 --body`, 100k steps,
4 distractor bits:

| | Splits made (all runs) | Score, last 10k (s0 / s1) | Wall-eval score |
|---|---|---|---|
| hand-made contexts (section 14) | — | +0.83 / +0.81 (last 10k window) | +0.77 |
| grown, touch + distractors | touch only: 7 / 6 splits | +0.74 / +0.81 | +0.78 |
| grown, + place bins (7 per axis) | touch, once the right-edge x bin | +0.79 / +0.81 | +0.82 |

- **It rediscovers the four walls** (first split in every run: down; then right,
  left, up) **and corners** (e.g. down∧right, left∧up), and **never splits on a
  distractor**. With place bins, it once took the right-edge place bin inside the
  "down" context instead of right touch: a near-equivalent, relevant node.
- Foe hits by place (`wall_eval.py`, 2 agents × 2 test worlds × 10k steps):

  | | Open | Against a wall | In a corner |
  |---|---|---|---|
  | no body sense | 8.9% | 16.1% | 26.7% |
  | hand-made contexts (with/without back-off pooled) | 7.8% | 8.6% | 25.6% |
  | **grown, touch + distractors** | 9.3% | **8.8%** | **17.9%** |
  | **grown, + place bins** | 5.4% | **5.1%** | **13.3%** |

  Corners improve over the hand-made contexts: a grown corner context starts from
  its parent wall's kernel (the candidate learned inside it), not from the general
  kernel, which was the fix section 14 asked for.
- **Cost:** each context keeps 2 × (number of bits) candidate kernels. Runs seemed
  ~5× slower, but that was BLAS thread contention between 4 parallel runs (fixed in
  section 16). With one thread per run, `--ctx-grow` costs nothing measurable
  (201 s vs 198 s for 30k steps).
- **Not done yet:** pruning or merging contexts (PLAN rule 2); the tree only grows.
  Splits keep coming slowly (last ones at 60–90k steps); whether it stops on its own
  needs longer runs.

### 16. Patch and object types grown on error (`--grow-rule error`, `grow_error.py`, `results/grow_error/`; PLAN step 2)

Novelty growth adds a type whenever an input matches no type well (cosine < 0.6),
until a hand-set cap. The current agent fills both caps (200 patch types, 300 object
types). The new rule is the same for both layers: a type lives on the reconstruction
error it removes and pays a fixed cost per step.

- **Error:** inputs are unit vectors (a 5×5 patch; a 7×7 window of patch-type counts).
  A type reconstructs an input by projection, leaving error 1 − sim². With no
  matching type, the error is 1.
- **Worth of a type:** the error that would come back without it, i.e.
  sim(best)² − sim(second best)² on every input it wins. It is a running average,
  count-based at first, then over 5k steps. A near-duplicate is worth ~0 because its
  twin is second best.
- **Pay:** every type costs `--node-cost` per step (one number for both layers).
  - **Prune slowly:** below half the cost after a 3k-step grace period, the type
    dies.
  - **Merge, don't delete:** a dead patch type hands its object-prototype weights
    and feedback synapses to its nearest surviving type. A dead object type clears
    its value links, shift kernels and maps.
- **Grow fast, on persistent error:**
  - Each step, the worst-reconstructed input seeds one of 16 candidates, unless a
    candidate already beats its type.
  - Candidates don't light up. They only measure the error they *would* remove and
    drift toward the inputs they would win.
  - Worth > cost for 100 steps → the candidate becomes a type. A one-off pattern
    never pays.
- **No caps:** arrays are preallocated for 512 types; dead slots are reused.

Forage, `whole --body` (hand-made contexts), 100k steps, mean of 2k-step windows over
60–100k (`summary.py`):

| Growth | Seed | Foe hits | Food | Score | Patch types | Object types (born / died) |
|---|---|---|---|---|---|---|
| novelty, caps 200/300 | 0 | 7.8% | 86.0% | +0.78 | 200 (cap) | 300 (cap) |
| novelty, caps 200/300 | 1 | 6.1% | 87.4% | +0.81 | 200 (cap) | 300 (cap) |
| error, cost 0.005 | 0 | 3.3% | 53.9% | +0.51 | 445 | 510 (cap; 1602 / 1092) |
| error, cost 0.01 | 0 | 5.2% | 72.8% | +0.68 | 279 | 340 (1298 / 958) |
| **error, cost 0.02** | 0 | 8.8% | 86.1% | **+0.77** | **177** | **216** (840 / 624) |
| **error, cost 0.02** | 1 | 6.1% | 86.1% | **+0.80** | **174** | **214** (895 / 681) |
| error, cost 0.04 | 0 | 17.6% | 89.7% | +0.72 | 97 | 118 (533 / 415) |
| error, cost 0.08 | 0 | 17.3% | 91.2% | +0.74 | 48 | 54 (150 / 96) |

- **At cost 0.02 it matches novelty growth** (+0.77/+0.80 vs +0.78/+0.81) with
  ~12% fewer patch types and ~28% fewer object types. No cap or novelty threshold is
  needed; one cost replaces them.
- **Size settles.**
  - Patch types: about 165 by 30k steps, then 170–177.
  - Object types: still creeping up slowly (about 205 → 215 over 50–100k).
- **The cost trades food against foes:**
  - **Too many types (cheap):** value is spread over many rarely-lit nodes, and food
    catching learns slowly (54% at 0.005).
  - **Too few (expensive):** food and foe parts share types, so the agent approaches
    foes too (17% hits).
  - The working range is narrow (0.01–0.04). Whether 0.02 transfers to other tasks is
    step 5's test.
- **Churn:** object types turn over a lot (840 born, 624 died at 0.02). Many
  candidates pay for a while, then lose to later types. Patch types are stable
  (287 born, 110 died).
- **Not tested yet:** Pong (deferred to the end).

**Polish: churn and the cost range** (seed 0 unless noted; seed-to-seed noise is about ±0.03):

| Variant | Cost | Score | Patch / object types | Object born / died |
|---|---|---|---|---|
| baseline (above) | 0.02 | +0.77 / +0.80 (s0/s1) | 177 / 216 | 840 / 624 |
| candidates tried 1000 steps (`cand_age=1000`) | 0.01–0.04 | ≈ 0 (avoids everything) | 59–175 / 54–188 | 82–223 / 28–35 |
| new type inherits parent's links (`inherit=1`) | 0.01 / 0.02 / 0.04 | +0.60 / +0.72 / +0.76 | 94–288 / 109–331 | churn unchanged |
| grow only above 2× cost (`promote_frac=2`) | 0.02 | +0.76 | 99 / 158 | 349 / 191 |
| **grow only when surely worth it (`z=2`)** | 0.005 | +0.66 | 293 / 278 | 297 / 19 |
| **`z=2`** | **0.01** | **+0.76 / +0.74 / +0.74 (s0/s1/s2)** | **~200 / ~192** | **~215 / ~22** |
| `z=2` | 0.02 | +0.72 / +0.76 (s0/s1) | 120 / 128 | ~157 / ~30 |
| `z=2` | 0.04 | +0.74 | 67 / 74 | 88 / 14 |
| novelty, caps 200/300 | — | +0.78 / +0.81 / +0.79 (s0/s1/s2) | 200 / 300 | — |

- **Why types churned:** almost every dead type died right at the end of its 3k-step
  grace (median age 3,050). Candidates were promoted on a 100-step estimate, and the
  best of 16 noisy estimates is always a lucky one.
- **The fix (`z=2`, a confidence bound):** promote only when the mean gain minus 2
  standard errors exceeds the cost. Gains come in bursts (balls), so a short lucky run
  no longer passes. Churn falls ~20×: about 215 object types born and ~22 died, against
  840 / 624.
- **Waiting longer instead fails.** With `cand_age=1000`, only 16 candidates are tried
  per 1,000 steps, so the vocabulary grows too slowly while it is still forming. The
  agent ended up avoiding everything.
- **Inheritance doesn't help.** Starting a new type from its parent's value links,
  shift kernels and object columns left churn and score unchanged, within noise.
- **Cost of the fix:** `z=2` at cost 0.01 scores +0.75 on average (3 seeds), against
  +0.79 for novelty: food 83% vs 86%. The no-bound version at 0.02 was closer
  (+0.77/+0.80) but churned.
- **Size:** patch types settle at ~200. Object types keep rising slowly (~3 per 5k
  steps at 100k).
- **The cost range is still narrow, and it is about value, not reconstruction.**
  - Across every variant, ~200 object types give the fewest foe hits. ~120 or fewer
    merge food and foe parts (hits 14–18%). ~280 or more spread value thin (food
    ≤ 72%).
  - Reconstruction worth can't see whether a type separates food from foe. Novelty's
    300 object types still score best.
  - The plan's second error, value, is the missing piece: a type should also be
    worth what value prediction loses without it.

**Value in worth (`value_worth`, object types only):**
- **Types:** if a type is merged into its nearest type (its heir), the value read
  at its lit positions changes by Δ, from its own links to the heir's. Worth +=
  `value_worth` × Δ² (pain and reward).
- **Candidates:** shadow value links, fitted by LMS to the residual of the shared
  value error on the positions they would take over. Each candidate's error includes
  its own readout. Worth += `value_worth` × (shadow readout)².
- **Scale:** the Δ² values are ~1000× smaller than the reconstruction worth, so
  weights of 300–3000 were tried.
- **Dropped variants:**
  - Starting a promoted type from its parent's links plus its shadow links made the
    value links blow up (score ≈ 0).
  - The first shadow rule, without its own readout in the error, integrated the
    error and diverged.

| `value_worth` (cost 0.01, `z=2`) | Score | Foe hits | Food | Object types |
|---|---|---|---|---|
| 0 (3 seeds) | +0.76 / +0.74 / +0.74 | 7.7–9.1% | 82–83% | ~192 |
| 300 | +0.76 | 7.1% | 83.2% | 203 |
| **1000 (3 seeds)** | **+0.73 / +0.73 / +0.77** | 6.6–11.2% | 81–84% | ~200 |
| 3000 | +0.76 | 5.1% | 81.2% | 207 |
| 1000, cost 0.02 | +0.76 | 13.9% | 89.7% | — |

- **No gain:** +0.74 mean at weight 1000, against +0.75 without value and +0.79 for
  novelty. The cost range is not wider: cost 0.02 still merges food with foe
  (hits 14%).
- **Why:** value only reaches pruning, not growth.
  - At weight 1000, value is ~70% of the worth of existing types (Δ² summed ≈ 0.012
    per step), so it keeps them alive.
  - Candidates' shadow links stay near zero (value part ≈ 0). The types already lit
    at the same positions absorb the shared error, leaving no residual for a
    candidate to explain.
  - So no type is ever *born* for value, which is what splitting a food part from a
    foe part needs.
- **What could work instead:**
  - Credit value error locally: seed candidates from inputs lit just before large
    value surprises.
  - Or split a type whose value error stays high and bimodal: the same type is
    followed by both food and pain.
- **Speed:** with 4 runs in parallel, each numpy process started several BLAS threads.
  Small matrix products then ran ~15× slower (11 ms instead of 0.7 ms). `train.py`
  now defaults to one thread per run: 100k steps take ~10 min instead of 1–2.5 h.

### 17. Baseline: a standard network trained by backprop (`--brain backprop`, `backprop_brain.py`, `results/backprop/`)

For comparison: the usual deep-RL recipe, with the same eye, moves and reward, and
about as many weights as the object brain uses for behaviour (patch types 5k +
object prototypes 60k + value links 118k + shift kernels 122k ≈ 305k; the recall
weights are left out).

- **Network (302,709 weights, plain numpy):** last 4 frames → conv 16 × 5×5,
  stride 2 (the same 14×14 grid as the patch layer) → conv 32 × 3×3, stride 2 →
  fc 256 → 5 Q-values. All layers use ReLU.
- **Learning:** double DQN, replay buffer of 100k steps, target net updated every
  2k steps, 3-step returns, Huber loss, Adam (lr 2.5e-4), one batch of 32 every
  step. Gradients were checked by finite differences (relative error 1e-9).
- **Exploration:** ε falls from 1 to 0.05 over the first 20k steps. That matches the
  object brain's 20k-step watching phase and its 5% exploration afterwards.
- **Not built in:** nothing about balls, food, foes, shifts or depth.

Forage, 100k steps. "End" is the mean of the last five 2k-step windows, as in the
summary table.

| Run | Foe hits (end) | Food (end) | Score (end) | Score, 60–100k mean | At 20k |
|---|---|---|---|---|---|
| γ 0.95, seed 0 | 10.4% | 79.8% | +0.69 | +0.68 | +0.65 |
| γ 0.95, seed 1 | 12.9% | 82.0% | +0.69 | +0.71 | +0.64 |
| γ 0.95, seed 2 | 13.2% | 85.9% | +0.73 | +0.71 | +0.54 |
| γ 0.99, seed 0 | 12.7% | 73.8% | +0.61 | +0.63 | +0.64 |
| object + chain 0.9 + delay 3 (4 seeds) | 9–11% | 84–87% | +0.74 to +0.76 | — | random moves (watching) |

- **The local brain is a little better at the end:** +0.74 to +0.76 vs +0.69 to
  +0.73, with fewer foe hits (9–11% vs 10–13%). The gap is small: about 2 seed
  spreads.
- **Backprop is not faster; the watching phase was.** It scores +0.54 to +0.65 at
  20k steps while the object brain is still only watching. Acting from step 0
  (`--pretrain 0`, below), the object brain learns as fast as backprop. Backprop
  gains only ~0.05 from 20k to 100k, and windows swing by ±0.1 (foe hits 7–26%).
- **Longer discount hurts:** with γ 0.99, food falls to 74% (+0.61). With γ 0.95,
  the horizon is about 20 frames, close to the ~10 frames before impact in which food and foe
  can be told apart.
- **Cost:** about 12 ms per step in numpy (100k steps ≈ 20 min with 4 runs in
  parallel). The object brain takes about 6 ms per step (100k steps ≈ 10 min).
- **Caveats:** the DQN hyperparameters were not tuned. The setup is standard
  Atari-style, scaled down. Its 4-frame stack is a shorter memory than fading
  opacity.

**Object brain acting from the start** (`--pretrain 0`: no watching phase; 5%
exploration from step 0; `results/object_nopretrain/`). Object brain + chain 0.9 +
delay 3 on forage, 100k steps. Scores are means over 2k-step windows. The last
column matches the summary table (last 25k steps).

| Run | 0–10k | 10–20k | 40–50k | 75–100k |
|---|---|---|---|---|
| object, no watching, seed 0 | +0.16 | +0.55 | +0.71 | +0.76 (foe 12%, food 88%) |
| object, no watching, seed 1 | +0.18 | +0.43 | +0.69 | +0.73 (foe 11%, food 84%) |
| object, no watching, seed 2 | +0.13 | +0.55 | +0.72 | +0.76 (foe 13%, food 89%) |
| backprop, seeds 0–2 | +0.07 to +0.16 | +0.45 to +0.48 | +0.67 to +0.70 | +0.68 to +0.72 |
| object with 20k watching (4 seeds) | random | random | — | +0.74 to +0.76 (foe 9–11%) |

- **The watching phase isn't needed:** the final score is the same (+0.73 to
  +0.76), and the brain is useful 20k steps sooner.
- **Learning speed matches backprop:** at every point it is equal or slightly ahead,
  at the same weight count. Object types still fill the 300 cap.
- **What watching may buy:** foe hits at the end are 11–13% without it vs 9–11%
  with it. This is within about 2 seed spreads.

**With wall touch** (`--body`, `results/backprop_body/`). Backprop gets the 4
touch bits of its last 4 frames. They feed fc1 next to the conv output (+4k
weights, 306,805 in total). Like `whole --body`, it gets touch only, not position.
Both brains act from step 0 (backprop: ε decays over 20k steps). Scores are means
over 2k-step windows.

| Run | 0–10k | 10–20k | 40–50k | 60–100k | Foe / food, 60–100k |
|---|---|---|---|---|---|
| backprop + touch, s0 / s1 / s2 | +0.10 / +0.10 / +0.09 | +0.44 / +0.44 / +0.45 | +0.74 / +0.69 / +0.72 | +0.72 / +0.72 / +0.73 | 11–12% / 83–85% |
| backprop, vision only (same metric) | — | — | — | +0.68 / +0.71 / +0.71 | 13% / 81–85% |
| `whole --body`, no watching, s0 / s1 / s2 | +0.12 / +0.09 / +0.15 | +0.52 / +0.48 / +0.53 | +0.78 / +0.76 / +0.69 | +0.80 / +0.81 / +0.74 | 5–7% / 81–87% |
| `whole --body`, 20k watching (section 16) | random | random | — | +0.78 / +0.81 / +0.79 | 6–8% / 85–87% |

- **Touch helps backprop a little:** +0.72 mean vs +0.70, with foe hits 11% vs 13%.
  That is within about 1–2 seed spreads.
- **The local brain's lead holds:** +0.78 to +0.79 mean vs +0.72. It hits about half
  as many foes (5–7% vs 11–12%) and catches as much food.
- **Learning speed:** the local brain is equal or slightly ahead at every point.
- **Not measured:** the wall and corner breakdown (`results/body/wall_eval.py`). It
  needs the trained agents, which these runs didn't save.
- **Still unequal:** tuning and built-in structure favour the local brain; replay
  favours backprop (see the caveats above).

## Open problems / next steps

- **Strategy / walls:** the agent learns from vision how moves work at each wall
  (section 14) but doesn't learn to stay off walls; corners still need back-off to the
  single-wall contexts. Value on body nodes is too noisy. Ideas: a slower
  strategy layer that compares outcomes per context over long windows, or value on
  touch learned only from the residual that vision can't explain.
- **Object permanence:** keep a ball's identity (food or foe) tracked after it leaves
  the view. Most side hits are foes seen clearly a few frames earlier, then forgotten.

- **Pong:** learning is unstable in the egocentric view and absent in the normal view
  (see type transitions below). Ideas: relation nodes ("object at offset d from the
  thing that moves when I move"), or stabilising the egocentric learning. Needs more seeds,
  and probably a value that keeps discriminating once play improves.

- **Top-down shape:** whole-object nodes centred on the object recall sharp shapes and
  complete half-hidden rings about half the time (section 13). Next: use recall for
  behaviour (imagine food → steer toward where it would be), and settle ambiguous
  slivers with context (motion, the previous frame).
- **Earlier commitment.** Food is valued from z ≈ 5 onward, not from 8–14 (at z ≥ 11
  a ring is under 1.5 px and looks like a disk, so that part is the eye's limit).
- **Habits** on top of the current best (they added nothing with the chain alone).
- **Dodge task** with the current best, to see whether it matches the reflex (3–6%).
- **Multi-step shift.** The learned kernel is one frame applied 4 times. It ignores
  type changes as balls grow, and the balls' own approach.
- **More seeds.** Most comparisons rest on 1–2 seeds.
- **64×64 eye with rescaled patches**, to test whether earlier recognition helps.
- **Reflex gating:** let a learned "is it food?" signal switch the reflex off, so
  instinct and learning stop fighting.
- **LEXICON.md** (on `main`) applies the same fading-trace idea to next-word prediction;
  not started.
