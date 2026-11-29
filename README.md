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

## Known limits / next experiments

- The reflex is too good on `dodge`. `forage` fixes that (see above); other options:
  curving balls, cluttered background, several balls at once.
- The world model is trained but not used yet. Next: feed its prediction to the actor
  (anticipation), or let the agent practice in imagination (Dreamer-style).
- `--curiosity` exists in `Agent` but is off; prediction error as reward may attract
  the agent *toward* balls. Worth testing.
- Single seed only; run several seeds before trusting the numbers.
- Spiking neurons not implemented; units are rate-based.
