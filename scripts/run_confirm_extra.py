"""Additions to the pre-specified confirmation requested in review (revision 5; declared as deviations).

  fixed    : raw delivery (R = 0) and DEJMPS R = 1 on the confirmation runs (seeds 200-211), so that ACED-deploy can
             be compared with the best fixed schedule on the same runs (the analysis plan listed R = 1; the first
             run omitted it).
  drtune   : exploratory depth rule over all frame sequences (plug-in choice with a margin), margin tuned on the
             development seeds 0-5 exactly as the DEJMPS depth rule was (fast drift and jumps, both regimes, both
             targets; highest mean goodput among margins whose violation rate stays within delta in every setting).
  drall    : the tuned all-frames depth rule on the confirmation runs.
  certdiag : composition of ACED-deploy's certification sample (delivered vs withheld pairs) on the confirmation runs
             (fast drift and jumps).
Results -> results/confirm_extra.json, results/drall_tune.json, results/cert_composition.json
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced.link import ALL_SCENARIOS  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402
from run_confirm import SCEN, SEEDS, cfg as confirm_cfg  # noqa: E402
from run_paper_benchmark import NISQ, zoo  # noqa: E402

N = 256
MARGINS = (0.0, 0.01, 0.02, 0.03)
TUNE = ROOT / "results" / "drall_tune.json"


def cfg(name):
    z = zoo()
    D = next(iter(z["DEJMPS R=2"].fixed_action.frames))
    if name == "Raw (R=0)":
        return PolicyConfig("raw", "fixed", fixed_action=Action(()))
    if name == "DEJMPS R=1":
        return PolicyConfig("d1", "fixed", fixed_action=Action((D,)))
    if name.startswith("Depth rule, all frames"):
        m = float(name.split("m=")[1].rstrip(")")) if "m=" in name else chosen_margin()
        return PolicyConfig("drall", "depthrule", tomo_frac=6 / N, extra={"margin": m, "forget": 0.97,
                                                                          "all_frames": True})
    return confirm_cfg(name)


def chosen_margin():
    rows = json.loads(TUNE.read_text())
    best, bg = None, -1
    for m in MARGINS:
        rr = [r for r in rows if abs(r["margin"] - m) < 1e-12]
        cells = {(r["regime"], r["F_target"]) for r in rr}
        ok = all(np.mean([r["violation"] for r in rr if (r["regime"], r["F_target"]) == c]) <= 0.1 for c in cells)
        g = np.mean([r["goodput"] for r in rr])
        if ok and g > bg:
            best, bg = m, g
    return best if best is not None else max(MARGINS)


def run(regime, sc, Ft, seed, pname):
    name = sc + ("_real" if regime == "realistic" else "")
    q = ALL_SCENARIOS[name].generate(seed)
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(cfg(pname), NISQ, Ft, rng)
    r = simulate(pol, q, NISQ, Ft, N, rng)
    return {"regime": regime, "scenario": sc, "F_target": Ft, "seed": seed, "policy": pname,
            "goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
            "abstain": float(r["abstain"].mean()), "depth": float(r["depth"].mean()), **violation_stats(r)}


def one(task):
    kind = task[0]
    if kind == "tune":
        _, rg, sc, Ft, seed, m = task
        r = run(rg, sc, Ft, seed, f"Depth rule, all frames (m={m})")
        r["margin"] = m
        return r
    if kind == "cert":
        _, rg, sc, Ft, seed = task
        name = sc + ("_real" if rg == "realistic" else "")
        q = ALL_SCENARIOS[name].generate(seed)
        rng = np.random.default_rng(1000 * seed + 17)
        pol = Policy(confirm_cfg("ACED-deploy"), NISQ, Ft, rng)
        state = {"deliver": True, "n_deliv": 0, "n_withheld": 0}
        plan0, cert0 = pol.plan, pol._certify

        def plan(t):
            p = plan0(t)
            state["deliver"] = p.deliver
            return p

        def certify(c):
            n = sum(v[0] for v in c["counts"].values())
            state["n_deliv" if state["deliver"] else "n_withheld"] += n
            return cert0(c)
        pol.plan, pol._certify = plan, certify
        simulate(pol, q, NISQ, Ft, N, rng)
        return {"regime": rg, "scenario": sc, "F_target": Ft, "seed": seed, "n_deliv": state["n_deliv"],
                "n_withheld": state["n_withheld"]}
    _, rg, sc, Ft, seed, pname = task
    return run(rg, sc, Ft, seed, pname)


def main(part):
    cells = [(rg, Ft) for rg in ("stress", "realistic") for Ft in (0.95, 0.97)]
    if part == "fixed":
        tasks = [("x", rg, s, Ft, k, p) for rg, Ft in cells for s in SCEN for k in SEEDS
                 for p in ("Raw (R=0)", "DEJMPS R=1")]
        dst = ROOT / "results" / "confirm_extra.json"
    elif part == "drtune":
        tasks = [("tune", rg, s, Ft, k, m) for rg, Ft in cells for s in ("fast_drift", "jumps") for k in range(6)
                 for m in MARGINS]
        dst = TUNE
    elif part == "drall":
        tasks = [("x", rg, s, Ft, k, "Depth rule, all frames") for rg, Ft in cells for s in SCEN for k in SEEDS]
        dst = ROOT / "results" / "confirm_extra.json"
    else:
        tasks = [("cert", rg, s, Ft, k) for rg, Ft in cells for s in ("fast_drift", "jumps") for k in SEEDS]
        dst = ROOT / "results" / "cert_composition.json"
    old = json.loads(dst.read_text()) if dst.exists() and part in ("fixed", "drall") else []
    names = {t[-1] for t in tasks} if part in ("fixed", "drall") else set()
    old = [r for r in old if r.get("policy") not in names]
    out, t0 = [], time.time()
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            out.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                print(f"[{part}] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                dst.write_text(json.dumps(old + out))
    if part == "drtune":
        print("chosen margin:", chosen_margin())


if __name__ == "__main__":
    for part in sys.argv[1].split(","):
        main(part)
