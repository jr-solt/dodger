# End goal: wire it up and it works

An agent where we only fix three things:

- **Input:** the senses (what it sees, hears, touches).
- **Output:** the motors (what it can control).
- **Motivation:** reward and pain (and other drives).

Everything in between grows by itself, as much as needed and no more: patch types, object nodes, spacing and resolution, contexts, deeper layers. Plugging the same brain into forage, dodge or Pong should work with no per-task tuning.

Today much of the middle is chosen by hand:
- patch size and spacing (the Pong `--stride 1` fix);
- node caps;
- which contexts exist (one per pattern of touched walls);
- the number of layers.

## The rule: grow, prune, pay

1. **Grow on persistent error, not novelty.**
   - Add a node, finer spacing in a region, or a new context only where predictions keep failing. That covers both the next frame and value.
   - The Pong stride fix is this rule done by hand: the learned shift couldn't predict the ball, so we added resolution. A rule should detect that.
   - Grow only where the error is also *predictable* from something available (a context node, a sub-cell position, the previous frame). Some error is noise, such as random ball spawns, and must not trigger endless growth.
2. **Prune what doesn't help** ("use it or lose it").
   - Nodes that rarely fire, or whose removal doesn't hurt prediction, die. Near-duplicates merge.
   - As in development: overproduce, then prune.
   - Prune slowly and grow fast. Judge a removal by the prediction loss it causes (value links, shift kernels and higher nodes depend on it), and prefer merging to deleting.
3. **A soft budget** (metabolic cost).
   - Every node pays a cost per step and survives only while its worth stays above that cost. Worth is the slow running average of how much worse prediction gets without it.
   - There are no hard caps; size settles where it is useful.

**Deeper hierarchies** grow the same way. When combinations at the top layer keep recurring and predict outcomes or the next frame, chunk them into a node in a new layer.

**Which error to use:**
- Next-frame error is dense and local (each cell, every step), so it is the main driver.
- Value error is rare and global (shared error). It can be localised through opacity (what was active just before), but it is noisier, so use it second.

## Steps

1. **Wall contexts (first test).**
   - Drop the hand-made rule of one context per pattern of touched walls.
   - Start with one context. Split it on a body or sense node when shift-prediction error stays high and correlates with that node.
   - Success: it rediscovers the four walls (and maybe corners), matches the current `--body` result (wall hits 16% → 9%, score about +0.80), and doesn't split on irrelevant nodes.
   - **Done** (`--ctx-grow`, FINDINGS 15): walls and corners rediscovered, no distractor splits, wall hits 5–9%, score +0.78/+0.82. Open: pruning/merging, whether growth stops. (The "5× slower" was BLAS thread contention, now fixed.)
2. **Patch types.**
   - Grow on next-frame or reconstruction error instead of novelty, with pruning and the cost, and no caps.
   - Compare with novelty growth on score and node count, in forage and Pong.
   - **Done on forage** (`--grow-rule error --node-cost 0.02`, FINDINGS 16): +0.77/+0.80 vs novelty +0.78/+0.81, with 175 patch and 215 object types instead of 200/300 at the caps. Patch types settle; object types creep slowly. Churn fixed by growing only when the worth is surely above the cost (`z=2`; +0.75 over 3 seeds at cost 0.01, ~200/190 types, ~20× less churn). Value worth (type kept for the value it carries, candidates via shadow value links) gave no gain (+0.74, 3 seeds): value protects types from pruning, but no candidate ever earns value, so no type is born to split food from foe. Open: Pong; growth driven by value surprise (seed or split where value error stays high).
3. **Local resolution.**
   - Add sub-cell nodes only where the shift keeps mispredicting (a fovea).
   - Success: the Pong ball-motion fix appears by itself, without `--stride 1`.
4. **Deeper layers.** Chunk recurring, predictive top-layer combinations.
5. **Same brain, every task.** Forage, dodge and Pong with identical settings.

## How to judge it

- **Score:** equal to or better than the hand-tuned agent.
- **Size:** fewer or similar nodes, with no caps hit.
- **Settings:** no per-task settings.
- **Stability:** size stops growing on a stable task.
