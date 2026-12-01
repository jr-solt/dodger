"""Mean learned view shift per move, per touch context.

  python results/body/kernel_diag.py agent_s0.pkl [agent_s1.pkl ...]
"""
import sys,pickle; import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
for s, path in enumerate(sys.argv[1:]):
    a=pickle.load(open(path,'rb')); D=a.D; n=a.n_feat_types()
    # type weights: how often each type was lit is unknown; use global kernel mass as 'seen'
    seen=a.K[0,:n].sum(1)>0.5
    def mean_dc(K,m):
        k=K[m,:n][seen]; k=k/np.maximum(k.sum(1,keepdims=True),1e-9)
        return (k@D[:,1]).mean(), (k@D[:,0]).mean()
    print('seed',s,'mean view shift (cols, rows) per move; left move should be + cols, right -')
    for key,name in [((),'open'),((0,),'left wall'),((1,),'right wall'),((2,),'top wall'),((3,),'bottom wall')]:
        K=a._ctx_effective(key)
        print(f'  {name:11s}', '  '.join(f"{mv}:({mean_dc(K,i)[0]:+.2f},{mean_dc(K,i)[1]:+.2f})" for i,mv in enumerate(['stay','left','right','up','down'])))
