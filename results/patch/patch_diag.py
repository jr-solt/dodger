"""Perception phase only: which patch types grow, and which fire mostly on food?"""
import sys, numpy as np
sys.path.insert(0, ".")
from world import BallWorld
from patch_brain import PatchAgent, save_patch_types
kw = eval("dict(%s)" % (sys.argv[1] if len(sys.argv) > 1 else ""))
w = BallWorld(seed=0, food_frac=0.5); ag = PatchAgent(pretrain=10**9, **kw)
f = w.reset(); hits = np.zeros((ag.max_types, 2)); grow = []
for t in range(1, 20001):
    f, _, _ = w.step(ag.act(f, 0.0))
    if t in (500, 2000, 10000): grow.append(ag.n_types)
    if t < 5000: continue
    for pos, _, food in w.balls:                     # label patches on each near ball
        z = pos[2]
        if z > 6 or z < 0.3: continue
        u = (pos[:2] - w.cam) / z / w.fov_half; c = (u + 1) * 16
        rad = w.ball_radius / z / w.fov_half * 16
        py = ag.lit_pos // ag.n_pos * ag.stride + ag.patch / 2
        px = ag.lit_pos % ag.n_pos * ag.stride + ag.patch / 2
        on = np.hypot(px - c[0], py - c[1]) < rad + 1
        np.add.at(hits[:, int(food)], np.unique(ag.lit_types[on]), 1)
tot = hits.sum(1); pur = np.where(tot > 20, hits[:, 1] / np.maximum(tot, 1), np.nan)
v = ~np.isnan(pur)
food_t = np.flatnonzero(pur > 0.8); foe_t = np.flatnonzero(pur < 0.2)
print(f"{sys.argv[1] if len(sys.argv)>1 else 'default':20s} types {ag.n_types} (after 500/2k/10k: {grow}); "
      f"food-specific (>80%) {len(food_t)}, foe-specific (<20%) {len(foe_t)}, of {v.sum()} active")
save_patch_types(ag, "/home/user/dodger/results/patch/patch_types.png", pur[: ag.n_types])
