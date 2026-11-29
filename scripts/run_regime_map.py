"""Regime map: where does closed-loop control pay off?

Grid: link error strength p = sin^2(alpha/2) in {0.0075, 0.02, 0.045, 0.09} x targets F* in {0.94, ..., 0.98}.
Drift shapes: every non-static scenario (slow drift, fast drift, jumps, diurnal); the drift amplitude scales with
the mean rotation (same relative drift as the stress case). Fresh seeds 300-305 (never used for design or tuning).
Policies: Oracle, ACED, ACED-deploy (pre-specified), periodic tomography 2% + heralds, the depth rule, and the
fixed DEJMPS schedules R = 1, 2, 3, and raw delivery (R = 0, added after the first pass; fixed
policies involve no tuning).
Results -> results/regime_map.json (one record per run; resumable).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced.link import SCENARIOS  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402
from run_paper_benchmark import NISQ, zoo  # noqa: E402

PS = (0.0075, 0.02, 0.045, 0.09)
TARGETS = (0.94, 0.95, 0.96, 0.97, 0.98)
SCEN = ("slow_drift", "fast_drift", "jumps", "diurnal")
SEEDS = range(300, 306)
N = 256
DST = ROOT / "results" / "regime_map.json"


def policies():
    z = zoo()
    D = next(iter(z["DEJMPS R=2"].fixed_action.frames))
    return {"Oracle": z["Oracle"], "ACED": z["ACED"], "ACED-deploy": z["ACED-deploy"],
            "Tomography 2% + heralds": PolicyConfig("th2", "adaptive", tomo_frac=6 / N, use_heralds=True,
                                                        planner="chance"),
            "Depth rule (tomography 2%)": z["Depth rule (tomography 2%)"],
            "Raw (R=0)": PolicyConfig("raw", "fixed", fixed_action=Action(())),
            "DEJMPS R=1": PolicyConfig("d1", "fixed", fixed_action=Action((D,))),
            "DEJMPS R=2": z["DEJMPS R=2"], "DEJMPS R=3": z["DEJMPS R=3"]}


def scenario(name, p):
    base = SCENARIOS[name]
    a = float(2 * np.arcsin(np.sqrt(p)))
    return replace(base, name=f"{name}_p{p}", alpha_mean=a, alpha_sd=base.alpha_sd * a / base.alpha_mean)


def one(task):
    p, Ft, sc, seed, pname = task
    q = scenario(sc, p).generate(seed)
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(policies()[pname], NISQ, Ft, rng)
    r = simulate(pol, q, NISQ, Ft, N, rng)
    return {"p": p, "F_target": Ft, "scenario": sc, "seed": seed, "policy": pname,
            "goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
            "abstain": float(r["abstain"].mean()), "depth": float(r["depth"].mean()), **violation_stats(r)}


if __name__ == "__main__":
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    done = json.loads(DST.read_text()) if DST.exists() else []
    seen = {(r["p"], r["F_target"], r["scenario"], r["seed"], r["policy"]) for r in done}
    names = [n for n in policies() if only is None or n in only]
    tasks = [(p, Ft, s, k, n) for p in PS for Ft in TARGETS for s in SCEN for k in SEEDS for n in names]
    tasks = [t for t in tasks if t not in seen]
    tasks.sort(key=lambda t: t[4] in ("Oracle", "Raw (R=0)", "DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3"))
    print(f"[map] {len(tasks)} runs to do", flush=True)
    t0 = time.time()
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            done.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                print(f"[map] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                DST.write_text(json.dumps(done))
