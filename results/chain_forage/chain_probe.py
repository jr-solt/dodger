"""Train an object/habit brain on forage, then probe how it values a single
food or foe ball at different distances (straight ahead, slightly off-centre)."""
import sys, json
import numpy as np
sys.path.insert(0, ".")
from train import run
from world import BallWorld

brain, chain, seed, steps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
mode = sys.argv[5] if len(sys.argv) > 5 else "global"
delay = int(sys.argv[7]) if len(sys.argv) > 7 else 1
curve, agent = run("learn", steps, seed, 5000, 2.0, task="forage",
                   agent_kw=dict(brain=brain, shift="learned", shared_error=True,
                                 chain=chain, chain_mode=mode, delay=delay))
w = BallWorld(seed=99, food_frac=0.5)
agent.learn_on = False
n = agent.n_obj
val = agent.value(n)
probe = {}
for food in (True, False):
    row = []
    for z in (14, 11, 8, 5, 3, 1.5):
        vs = []
        for off in ((0, 0), (0.4, 0), (0, -0.4), (-0.3, 0.3)):
            w.balls = [[np.array([off[0], off[1], z]), np.zeros(3), food]]
            B = agent.feature_map(w.render())
            vs.append(float((B[:n] * val).sum()))
        row.append(round(float(np.mean(vs)), 3))
    probe["v_food" if food else "v_foe"] = row
last = curve[-5:]
hit = np.mean([c[1] for c in last]); eat = np.mean([c[2] for c in last])
out = dict(brain=brain, chain=chain, mode=mode, delay=delay, seed=seed, hit=hit, food=eat, score=eat - hit,
           probe_z=[14, 11, 8, 5, 3, 1.5], **probe)
print(json.dumps(out))
with open(f"results/chain_forage/{brain}_c{chain}{'_local' if mode == 'local' else ''}{f'_d{delay}' if delay > 1 else ''}_s{seed}.json", "w") as fh:
    json.dump(out, fh)
if len(sys.argv) > 6 and sys.argv[6]:                      # optional: save the trained agent
    import pickle
    agent.learn_on = True
    pickle.dump(agent, open(sys.argv[6], "wb"))
