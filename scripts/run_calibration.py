"""Calibration of ACED's risk predictions and choice of the final inference variant.

For each epoch we log the posterior-predictive probability P(F >= F*) of the
chosen protocol and whether the delivered pairs actually met F*.  A calibrated
controller has empirical success ~ predicted probability; the chance constraint
then bounds violations by delta.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aced.bell import LocalNoise  # noqa: E402
from aced.link import SCENARIOS  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate  # noqa: E402

NISQ = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
F_T = 0.95

VARIANTS = {
    "fixed device": PolicyConfig("fixed", "adaptive", use_heralds=True, planner="chance"),
    "joint (device-aware)": PolicyConfig("joint", "adaptive", use_heralds=True, planner="chance", device_range=2.5),
    "fixed, tempered 0.5": PolicyConfig("temp", "adaptive", use_heralds=True, planner="chance", pf_temper=0.5),
    "joint, tempered 0.5": PolicyConfig("jt", "adaptive", use_heralds=True, planner="chance", device_range=2.5,
                                        pf_temper=0.5),
    "Oracle": PolicyConfig("o", "oracle"),
}


def one(task):
    var, scen, seed, N = task
    q = SCENARIOS[scen].generate(seed)
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(VARIANTS[var], NISQ, F_T, rng)
    r = simulate(pol, q, NISQ, F_T, N, rng)
    deliv = r["n_out"] > 0
    return {"variant": var, "scenario": scen, "seed": seed, "N": N,
            "goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
            "p_ok": r["p_ok"][deliv].round(4).tolist(),
            "ok": (r["F_out"][deliv] >= F_T).astype(int).tolist()}


def main(seeds=6, procs=2):
    tasks = [(v, s, seed, N) for v in VARIANTS for s in ("fast_drift", "jumps", "diurnal")
             for seed in range(seeds) for N in (96, 256)]
    with Pool(procs) as p:
        res = p.map(one, tasks, chunksize=1)
    (ROOT / "results" / "calibration.json").write_text(json.dumps(res))
    for N in (96, 256):
        for v in VARIANTS:
            sel = [r for r in res if r["variant"] == v and r["N"] == N]
            orc = {(r["scenario"], r["seed"]): r["goodput"] for r in res if r["variant"] == "Oracle" and r["N"] == N}
            ratio = np.mean([r["goodput"] / orc[(r["scenario"], r["seed"])] for r in sel])
            po = np.concatenate([r["p_ok"] for r in sel])
            ok = np.concatenate([r["ok"] for r in sel])
            brier = float(np.mean((po - ok) ** 2)) if len(po) else np.nan
            print(f"N={N:3d} {v:22s} goodput/oracle={ratio:.3f} viol={np.mean([r['violation'] for r in sel]):.3f} "
                  f"mean P(ok)={po.mean():.3f} empirical={ok.mean():.3f} brier={brier:.4f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
