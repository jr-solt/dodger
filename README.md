# Dodger: brain-style agents that learn with local rules only

A camera in a 3D world. Balls fly at it. A small "brain" sees a 32×32 black-and-white
image and learns what to do, **without backpropagation**: every weight change uses only
signals available at that connection (plus broadcast reward/pain signals).

**Full results and lessons: [FINDINGS.md](FINDINGS.md).**

## Tasks

- **Dodge** (default): every ball hurts. Metric: hit rate (random ≈ 40%).
- **Forage** (`--task forage`): solid disks are foes (−1 on hit), hollow rings are
  food (+1 on catch). Metric: score = food catch rate − foe hit rate (random ≈ 0). A
  hardwired looming reflex can't solve it, because it flees food too.

## Brains

| `--brain` | File | Idea | Forage score | Dodge hits |
|---|---|---|---|---|
| `old` (default) | `brain.py` | Sparse-coding cortex + actor-critic with dopamine-like TD | +0.07 (no discrimination) | 10% |
| `matrix` | `matrix_brain.py` | Recurrent spiking network, reward/pain nodes, modulated STDP | — | 33% |
| `opacity` | `opacity_brain.py` | Fading node opacity (short-term) + reward/pain snapshots (long-term) | ≈ 0 | 14% |
| `grow` | `grow_brain.py` | Grows whole-scene pattern nodes by novelty | +0.12 | 19% |
| `patch` | `patch_brain.py` | Grows 5×5 patch types shared across the eye | ≈ 0 (locks in) | — |
| `imagine` | `imagine_brain.py` | Patch features → reward/pain links; imagines each move, picks the best | +0.22 to +0.35 (no discrimination) | 13% |
| **`object`** | `imagine_brain.py` | + grown object types ("patch of patches"), shared-error learning | **+0.14, discriminates** | — |
| `habit` | `imagine_brain.py` | + "salient object → move" habits confirmed by real outcomes | +0.15 to +0.17 | — |
| `whole` | `imagine_brain.py` | `object` + whole-object nodes centred on each ball, for recall and completion (behaviour as `object`) | as `object` | — |
| `object --chain 0.9` | `imagine_brain.py` | + chained value: each frame learns from the next frame's prediction (local TD) | +0.48 to +0.49 | — |
| **`object --chain 0.9 --delay 3`** | `imagine_brain.py` | + outcomes linked to the view 3 frames earlier (close food looks like a foe) | **+0.74 to +0.76 (4 seeds), foe hits 9–11%** | — |
| `whole ... --body` | `imagine_brain.py` | + wall touch; the learned view shift is kept per touch context, so what a move does at a wall is learned from vision | +0.78 to +0.81 (2 seeds), wall hits 16% → 9% | — |
| `whole ... --body --ctx-grow` | `imagine_brain.py` | contexts grown, not hand-made: one context splits on the sense bit its shift residual correlates with | +0.78 / +0.82, wall hits 5–9%, corners 13–18% | — |
| `whole ... --body --grow-rule error --node-cost 0.02` | `grow_error.py` | patch and object types live on the reconstruction error they remove and pay a cost per step; no caps | +0.77 / +0.80 with 175 patch, 215 object types (novelty: 200, 300 at cap) | — |
| `backprop` (baseline) | `backprop_brain.py` | **Not local:** standard double DQN, a conv net (302k weights, ≈ object brain's 305k) trained by backprop | +0.69 to +0.73 (3 seeds), foe hits 10–13%. The object brain matches its learning speed when it acts from step 0 (`--pretrain 0`). With wall touch (`--body`): +0.72 to +0.73, foe hits 11–12%, vs `whole --body` +0.74 to +0.81, foe hits 5–8% | — |

Reflex alone: 3–6% hits on dodge, ≈ 0 on forage. Scores are from 100k steps on 1–2
seeds; see [FINDINGS.md](FINDINGS.md).

### Current best: object brain with chained, delayed value and imagination

1. **See:** 5×5 patch types and object types, both grown by novelty and shared across
   positions. Each (type, position) node has a fading opacity.
2. **Predict:** object nodes link to reward and pain nodes, learned with one shared
   error from what really happened plus γ × what the next frame predicts (chained
   value, so far balls get value too). Each outcome is linked to the view 3 frames
   before it, because at contact food and foe both fill the view.
3. **Imagine:** for each move, shift the opacity map 4 frames ahead using a shift
   learned from co-firing, then score predicted reward − pain.
4. **Act:** pick the best imagined move (optionally a habit move if the salient object
   has a confirmed one; habits add nothing once value is chained).

### Atari Pong (Atari 100k protocol)

`pong.py` runs the brains on Pong: 100k agent steps, frame skip 4, the same 32×32
black-and-white eye. Result: **about random** (−20.7). Published sample-efficient
deep-RL agents score −19.3 to +20.1; a hand-coded tracker on our frames scores +10.

- Normal view: −21; the paddle parks at one end and the ball-vs-paddle relation is
  barely learned.
- Egocentric view (`--ego --no-walls`, frame centred on our paddle) with type
  transitions and motion: real but unstable learning. Moves agree with the tracker
  50–60% (random 33%), and one seed reached −13 over 5k steps before drifting back.
  Best end score −16 (one seed).
- With graded pain and a small reward for returning the ball (`--graded
  --return-reward 0.3`: senses of pain intensity and touch; other
  Atari 100k agents get only the score): steady learning to hit the ball, returns
  ~2.7× random at 100k steps, but almost no points won (−20). A 500k-step run (4
  seeds) plateaus by 100k: returns ~2× random, score still −20.

Details: [FINDINGS.md](FINDINGS.md#11-atari-pong-under-the-atari-100k-protocol-pongpy).

```bash
pip install "gymnasium[atari]" ale-py
python pong.py --random
python pong.py --ego --no-walls --brain imagine --shared-error --chain 0.9 --delay 3 \
               --shift transitions --motion --horizon 4
```

### Imagining from a cue (top-down feedback)

The object brain also learns feedback synapses (object → patch types → pixels) by
co-firing, so it can imagine from a cue with nothing in view: `agent.recall(obj)`,
"something good/bad" via `agent.cue_value(±1)`, or fill in a hidden part with
`agent.complete(frame, mask)`. Recalled views match each object's real look (r 0.90 vs
0.52 for other objects) and a "good" cue recalls food 98–100% of the time. Images are
blurry, though, and completion loses a ring's hole.

`--brain whole` adds whole-object nodes centred on the object: touching patches form
one group, identified by its parts, with feedback straight to pixels in the object's
own frame. Cues then recall sharp rings and disks, and a half-hidden ball is filled in
at r 0.80 (part nodes 0.34). Rings keep their hole about half the time (part nodes
never). Behaviour is unchanged. See
[FINDINGS.md](FINDINGS.md#12-top-down-feedback-imagining-from-a-cue-objectagent-resultsrecall),
sections 12–13.

```bash
python results/recall/recall_demo.py 0 100000 object   # trains, then tests recall
python results/recall/recall_demo.py 0 100000 whole
```

## Run

```bash
pip install -r requirements.txt
export OMP_NUM_THREADS=1        # much faster when running several jobs at once

python train.py --compare                              # old brain, dodge, all 4 conditions
python train.py --mode learn --gif                     # one condition + GIF of what it sees
python train.py --task forage --compare --steps 100000 --window 5000

# newer brains (forage)
python train.py --brain imagine --shift learned --task forage --mode learn --steps 100000 --window 5000
python train.py --brain object  --shift learned --shared-error --task forage --compare --steps 100000 --window 5000
python train.py --brain habit   --shift learned --shared-error --task forage --mode learn --steps 100000 --window 5000
python train.py --brain object  --shift learned --shared-error --chain 0.9 --delay 3 --task forage --mode learn --steps 100000 --window 5000  # current best
```

Conditions (`--mode` / `--compare`): `random`, `reflex`, `learn`, `learn+reflex`.

Useful flags:

| Flag | Effect |
|---|---|
| `--task {dodge,forage}` | which task |
| `--pretrain N` | grow/patch/imagine/object/habit: N steps of watching only (random moves) first, default 20k |
| `--shift {builtin,learned}` | imagine/object/habit: how a move shifts the view |
| `--shared-error` | imagine/object/habit: outcome links learn from one shared error |
| `--chain γ` | imagine/object/habit: chained value (local TD) with discount γ, 0 = off |
| `--chain-mode {global,local}` | chain bootstraps from the whole next view, or only from what lights nearby |
| `--delay D` | link real outcomes to the view D frames earlier (default 1) |
| `--shift transitions` | learn type k at p → type k′ at p+d per move (sees sub-cell motion, growing balls) |
| `--motion` | patches also see pixels that just turned on/off (direction) |
| `--horizon N` | frames imagined ahead (default 4) |
| `--grow-rule error` | patch/object types grow on persistent reconstruction error and are pruned by worth vs `--node-cost` (0.02 works on forage; `--obj-cost`) |
| `--ctx-grow` | with `--body`: grow contexts from one by splitting on the bit the shift residual correlates with (`--ctx-distract N` test bits, `--ctx-split t`) |
| `--body` | wall touch; learned view shift kept per touch context (`--body-value`, `--place-bins N`: body value, hurts) |
| `--patch-mode {direct,scene}` | patch brain readout |
| `--relief` / `--no-relief` | reward when a foe passes without hitting (default on for `opacity`) |
| `--gamma`, `--trace-decay` | old brain credit assignment |

Outputs go to `results/` (or `results/<task>/`, or `--out`): `hit_rate.png`,
`curve_*.csv`, and brain-specific maps (`features_*`, `motor_*`, `patch_types_*`,
`outcomes_*`).

## Files

| Path | Contents |
|---|---|
| `world.py` | 3D ball world, dodge and forage |
| `pong.py` | Atari Pong adapter and runner (Atari 100k protocol) |
| `train.py` | training loop, conditions, plots |
| `brain.py`, `matrix_brain.py`, `opacity_brain.py`, `grow_brain.py`, `patch_brain.py`, `imagine_brain.py` | the brains (`imagine_brain.py` holds `ImagineAgent`, `ObjectAgent`, `HabitAgent`) |
| `results/` | saved runs per brain and task; `results/patch/patch_diag.py` checks patch-type purity; `results/chain_forage/chain_probe.py` trains and probes value by distance; `results/recall/recall_demo.py` tests top-down recall; `results/body/wall_eval.py` splits hits by open / wall / corner, `kernel_diag.py` shows the learned shift per context; `results/video/forage_video.py` renders a forage video |
| `FINDINGS.md` | everything tried, results, lessons, next steps |

## Next

- See [TODO.md](TODO.md): object permanence, strategy layer (stay off walls).
- End goal, [PLAN.md](PLAN.md): wire up input, output and motivation; everything else grows (on error), is pruned, and pays a cost.
- Commit to food earlier (valued from z ≈ 5 now); try the current best on dodge and with habits.
- Pong: relation nodes ("object at offset d from my paddle"), or stabilise the egocentric learning; more seeds.
- Multi-step learned shift, more seeds, 64×64 eye with rescaled patches.
- See [FINDINGS.md](FINDINGS.md#open-problems--next-steps).
