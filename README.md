# Dodger: a brain-style agent that learns to dodge balls with local rules only

A camera in a 3D world. Balls fly at it. A small "brain" sees a 32×32 black-and-white
image and learns to dodge, **without backpropagation**: every weight change uses only
signals available at that connection.

## Run

```bash
pip install -r requirements.txt
python train.py --compare            # all four conditions, ~3 min
python train.py --mode learn --gif   # one condition + GIF of what it sees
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

## Known limits / next experiments

- The reflex is too good: this task is easy for a hardwired looming detector. Make it
  harder (faster or curving balls, cluttered background, several balls at once) so
  learning has to beat the instinct.
- The world model is trained but not used yet. Next: feed its prediction to the actor
  (anticipation), or let the agent practice in imagination (Dreamer-style).
- `--curiosity` exists in `Agent` but is off; prediction error as reward may attract
  the agent *toward* balls. Worth testing.
- Single seed only; run several seeds before trusting the numbers.
- Spiking neurons not implemented; units are rate-based.
