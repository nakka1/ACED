"""Tuning of the deployable configuration (ACED-deploy) and of the depth rule on development seeds 0-5.
Reconstructed from the run that produced results/deploy_tuning.json (revision 4); running it reproduces that file.
Usage: python scripts/tune_deploy.py   (from the project root)
"""
import sys, json, itertools
import os; os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
from multiprocessing import Pool
import numpy as np
import run_paper_benchmark as rb, run_robustness as rr
from aced.policies import Policy, PolicyConfig
from aced.sim import simulate
from aced.link import ALL_SCENARIOS
A=dict(kind="adaptive", use_heralds=True, planner="chance")
CANDS={
 "D1 lcb1+abst+cov5+cert-detect2": PolicyConfig("d1", extra={"lcb_z":1.0,"abstain":True,"coverage_every":5,"certify":0.05,"certify_mode":"detect","certify_z":2.0}, **A),
 "D2 lcb1+abst+cov20+cert-detect2": PolicyConfig("d2", extra={"lcb_z":1.0,"abstain":True,"coverage_every":20,"certify":0.05,"certify_mode":"detect","certify_z":2.0}, **A),
 "D3 abst+cov5+cert-detect2": PolicyConfig("d3", extra={"abstain":True,"coverage_every":5,"certify":0.05,"certify_mode":"detect","certify_z":2.0}, **A),
 "ACED": PolicyConfig("a", **A),
 "Oracle": PolicyConfig("o","oracle"),
 "Oracle true": PolicyConfig("ot","oracle"),
}
DR={f"DR m{m} f{f}": PolicyConfig("dr","depthrule",tomo_frac=6/256,extra={"margin":m,"forget":f}) for m in (0.01,0.02,0.03) for f in (0.9,0.97)}
CANDS.update(DR)
SETTINGS=[("stress",0.95,"fast_drift",None),("stress",0.95,"jumps",None),("real",0.95,"fast_drift_real",None),("real",0.95,"jumps_real",None),
          ("real",0.97,"fast_drift_real",None),("real",0.97,"jumps_real",None),("stress x1.5",0.95,"fast_drift","device_x1.5"),("stress x1.5",0.95,"jumps","device_x1.5"),
          ("real x1.5",0.97,"fast_drift_real","device_x1.5"),("real x1.5",0.97,"jumps_real","device_x1.5")]
def one(t):
    (lab,Ft,sc,pert),seed,name=t
    truth=rr.TRUTH[pert] if pert else rb.NISQ
    q=ALL_SCENARIOS[sc].generate(seed); rng=np.random.default_rng(1000*seed+17)
    model=truth if name=="Oracle true" else rb.NISQ
    pol=Policy(CANDS[name],model,Ft,rng); r=simulate(pol,q,truth,Ft,256,rng)
    return {"setting":lab,"F":Ft,"scen":sc,"seed":seed,"policy":name,"goodput":float(r["goodput"].mean()),"violation":float(r["violation"].mean())}
if __name__ == "__main__":
    tasks=[(s,k,n) for s in SETTINGS for k in range(6) for n in CANDS]
    with Pool(2) as p: out=list(p.imap_unordered(one,tasks,chunksize=4))
    json.dump(out,open('results/deploy_tuning.json','w'))
    import collections
    g=collections.defaultdict(list)
    for r in out: g[(r['setting'],r['F'],r['policy'])].append(r)
    for k in sorted(g): print(k, round(100*np.mean([r['goodput'] for r in g[k]]),1), round(100*np.mean([r['violation'] for r in g[k]]),1))
