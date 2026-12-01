"""Train the forage agent with grown wall contexts and pickle it for wall_eval.py.

  python results/ctx_grow/run_ctx.py seed place_bins out.pkl [extra flags as k=v]
"""
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from train import run
seed, pb, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
kw = dict(brain="whole", pretrain=20000, shift="learned", shared_error=True, chain=0.9,
          chain_mode="global", delay=3, horizon=4, motion=False, body=True, body_value=False,
          place_bins=pb, ctx_grow=True, ctx_distract=4)
for a in sys.argv[4:]:
    k, v = a.split("="); kw[k] = type(kw[k])(eval(v)) if k in kw else eval(v)
curve, agent = run("learn", 100000, seed, 2000, 2.0, None, task="forage", agent_kw=kw, relief=False)
print(agent.ctx_report() if getattr(agent, "ctx_grow", False) else agent.ctx_seen)
pickle.dump(agent, open(out, "wb"))
