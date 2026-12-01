# To do

Both must **emerge** from generic, local mechanisms that work for any node, not
from hand-built modules (no ball tracker, no wall rule).

1. **Object permanence.** A ball that leaves the view should still exist in the brain.
   - Why: 46 of 47 foe hits came from foes seen clearly a few frames before, then
     forgotten. Feature opacity fades by 0.6 per frame, so they were gone within about
     3 frames. They came back as an ambiguous edge.
   - Generic route: the brain already predicts (learned shift, top-down completion of
     hidden parts). Let prediction keep activity alive where input is missing, on an
     internal map wider than the eye. An object sliding past the edge then keeps
     existing because it is predicted, not because it is tracked.
   - See FINDINGS section 14.
2. **Strategies** (e.g. "don't sit at the walls or in corners"). These should come out
   of the same value learning applied to all senses (vision and body) over longer time
   scales.
   - Why: the agent now imagines blocked moves correctly, but still spends about 30%
     of its time at walls (16% of foes hit there vs 9% in the open).
   - What failed: body nodes in the per-frame value. Place nodes became "being here is
     good", because value was confounded with where the agent already was.
   - Generic fixes to try:
     - value relative to a running baseline (what's better than usual here);
     - slower learning for always-on nodes;
     - a longer chain, so small but steady differences can accumulate.
   - See FINDINGS section 14.

## Later: the end goal

See [PLAN.md](PLAN.md). Fix only input, output and motivation. Everything in between
grows on persistent prediction error, is pruned when it doesn't help, and pays a
metabolic cost. First test: grow the wall contexts instead of hand-making them.
