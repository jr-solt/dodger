"""Forage, whole --body (hand contexts), patch/object types grown on error (PLAN step 2).

Usage: python results/grow_error/run_grow.py seed cost out.pkl [obj_cost|-] [k=v ...]
(k=v: ErrorGrowth settings, e.g. cand_age=1000)
"""
import os, pickle, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import train

seed, cost, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
obj_cost = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
gkw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[5:])}
vw = gkw.pop("value_worth", 0.0)
kw = dict(brain="whole", pretrain=20000, shift="learned", shared_error=True, chain=0.9,
          delay=3, body=True, grow_rule="error", node_cost=cost, obj_cost=obj_cost,
          max_types=512, max_obj=512, grow_kw=gkw, value_worth=vw)
curve, a = train.run("learn", 100000, seed, 2000, 2.0, None, task="forage", agent_kw=kw)
for nm, g in (("patch", a.pgrow), ("object", a.ogrow)):
    w = g.worth[:g.n][g.alive[:g.n]]
    print(f"{nm}: alive {g.n_alive} slots {g.n} born {g.born} died {g.died} full {g.full}  "
          f"worth pct5/50/95 {np.percentile(w, [5, 50, 95]).round(4)}")
    print("  alive per 5k:", [h[1] for h in g.hist[4::5]])
    ages = np.array([d[1] for d in g.deaths])
    if ages.size:
        print(f"  dead types' age: median {np.median(ages):.0f}, <5k {np.mean(ages < 5000):.0%}")
if vw:
    print(f"value part of worth (running mean per step): types {a.vdiag[0]:.4f}, candidates {a.vdiag[1]:.4f}; "
          f"total type worth {a.ogrow.worth[:a.ogrow.n].sum():.4f}")
r = np.mean([x[1] for x in curve[-5:]]); e = np.mean([x[2] for x in curve[-5:]])
print(f"Final (last 5 windows): hit {r:.1%} food {e:.1%} score {e - r:+.2f}")
pickle.dump(a, open(out, "wb"))
