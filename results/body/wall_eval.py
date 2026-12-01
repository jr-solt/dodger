"""Score split by where the camera is (open / against a wall / in a corner).

  python results/body/wall_eval.py agent.pkl world_seed steps
Learning stays on (as in training). Prints one JSON line.
"""
import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from world import BallWorld; from train import TASKS; import numpy as np, json, pickle
def load(p):
    ag = pickle.load(open(p, 'rb'))
    for k, v in dict(motion=False, prev_frame=None, freeze_shift=False, topdown=False).items():
        if not hasattr(ag, k): setattr(ag, k, v)
    return ag
pkl, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ag=load(pkl); body=getattr(ag,'body_on',False)
w=BallWorld(seed=seed,**TASKS['forage']); f,r=w.reset(),0.
st={k:[0,0,0,0,0] for k in('free','wall','corner')}
for t in range(steps):
    a=ag.act(f,r,w.body()) if body else ag.act(f,r); f,r,i=w.step(a)
    e=np.abs(w.cam)>=w.arena-1e-9; k='corner' if e.all() else 'wall' if e.any() else 'free'
    x=st[k]; x[0]+=1; x[1]+=i['hits']; x[2]+=i['arrived']; x[3]+=i['eaten']; x[4]+=i['food_arrived']
tot=np.array(list(st.values())).sum(0)
print(json.dumps({"pkl":pkl.split('/')[-1],"score":round(tot[3]/tot[4]-tot[1]/tot[2],3),
  "hit":round(tot[1]/tot[2],3),"food":round(tot[3]/tot[4],3),
  **{k:{"time":round(v[0]/steps,3),"hit":f"{v[1]}/{v[2]}","food":f"{v[3]}/{v[4]}"} for k,v in st.items()}}))
