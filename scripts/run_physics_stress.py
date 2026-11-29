"""Physics outside ACED's Pauli model, with an exact density-matrix truth.

1. Coherent (untwirled) residual rotation on the link: compare the full
   density-matrix protocol with ACED's Bell-diagonal model (open loop).
2. Amplitude damping (T1-like, non-unital) of stored qubits between rounds:
   open-loop model error and a closed-loop run where ACED only knows the
   Pauli-twirled approximation of the damping.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aced.bell import DEJMPS_FRAME, LocalNoise, run_protocol  # noqa: E402
from aced.dmtruth import (fidelity, raw_pair, run_dm_protocol, simulate_dm,  # noqa: E402
                          twirled_amplitude_damping_pair)
from aced.link import SCENARIOS, raw_state  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402

NISQ = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
F_T = 0.95
FRAMES = [(DEJMPS_FRAME, 0), (2, 0, 1), (0, 2, DEJMPS_FRAME), (1, 1), (5, 3)]


def open_loop():
    rng = np.random.default_rng(5)
    out = {"coherent": {"dF": 0.0, "dp": 0.0, "n": 0}, "damping": {}}
    for _ in range(60):
        n, a = rng.normal(size=3), rng.uniform(0.3, 1.0)
        rc, q = raw_pair(a, n, 0.04, 0.015), raw_state(a, n, 0.04, 0.015)
        for fr in FRAMES:
            rho, ps = run_dm_protocol(rc, fr, NISQ)
            qo, pl, _ = run_protocol(q, fr, NISQ)
            out["coherent"]["dF"] = max(out["coherent"]["dF"], abs(fidelity(rho) - qo[0]))
            out["coherent"]["dp"] = max(out["coherent"]["dp"], max(abs(x - y) for x, y in zip(ps, pl)))
            out["coherent"]["n"] += 1
    # the same 40 states for every gamma, so the damping levels are comparable
    states = []
    for _ in range(40):
        n, a = rng.normal(size=3), rng.uniform(0.3, 1.0)
        states.append((raw_pair(a, n, 0.04, 0.015), raw_pair(a, n, 0.04, 0.015, twirl=True),
                       raw_state(a, n, 0.04, 0.015)))
    for g in (0.01, 0.03, 0.1):
        tw = twirled_amplitude_damping_pair(g)
        nzi = replace(NISQ, idle_x=tw[1], idle_z=tw[2], idle_y=tw[3])
        dF, dp, dF_tw = [], [], []
        for rc, rt, q in states:
            for fr in FRAMES:
                rho, ps = run_dm_protocol(rc, fr, NISQ, gamma_idle=g)
                rho_t, _ = run_dm_protocol(rt, fr, NISQ, gamma_idle=g)
                qo, pl, _ = run_protocol(q, fr, nzi)
                dF.append(abs(fidelity(rho) - qo[0]))
                dF_tw.append(abs(fidelity(rho_t) - qo[0]))
                dp.append(max(abs(x - y) for x, y in zip(ps, pl)))
        out["damping"][str(g)] = {"dF": float(np.max(dF)), "dF_median": float(np.median(dF)),
                                  "dp": float(np.max(dp)), "dF_twirled_inputs": float(np.max(dF_tw)),
                                  "n": len(dF)}
    return out


def closed_loop(seeds=3, T=200, gamma=0.03):
    tw = twirled_amplitude_damping_pair(gamma)
    model = replace(NISQ, idle_x=tw[1], idle_z=tw[2], idle_y=tw[3])
    pols = {
        "Oracle (Pauli model)": PolicyConfig("o", "oracle"),
        "ACED": PolicyConfig("a", "adaptive", use_heralds=True, planner="chance"),
        "Tomography 10%": PolicyConfig("t", "adaptive", tomo_frac=0.1, planner="chance"),
        "DEJMPS R=3": PolicyConfig("d", "fixed", fixed_action=Action((DEJMPS_FRAME, 0, DEJMPS_FRAME))),
        "Oracle + margin 0.005": PolicyConfig("o", "oracle", extra={"plan_margin": 0.005}),
        "ACED + margin 0.005": PolicyConfig("a", "adaptive", use_heralds=True, planner="chance",
                                            extra={"plan_margin": 0.005}),
    }
    rows = []
    for scen in ("jumps", "fast_drift"):
        for seed in range(seeds):
            sc = replace(SCENARIOS[scen], T=T)
            q, params = sc.generate_physical(seed)
            rhos = [raw_pair(p["alpha"], p["n"], p["lam"], p["pz"]) for p in params]   # untwirled
            for name, pc in pols.items():
                rng = np.random.default_rng(1000 * seed + 17)
                pol = Policy(pc, model, F_T, rng)
                rec = simulate_dm(pol, rhos, NISQ, F_T, 256, rng, gamma_idle=gamma, q_model=q)
                rows.append({"scenario": scen, "seed": seed, "policy": name,
                             "goodput": float(rec["goodput"].mean()),
                             "violation": float(rec["violation"].mean()),
                             "F_out": float(rec["F_out"].mean())})
                print(scen, seed, name, round(rows[-1]["goodput"], 4), round(rows[-1]["violation"], 3), flush=True)
    return rows


def _ext_one(task):
    gamma, scen, seed, name = task
    tw = twirled_amplitude_damping_pair(gamma)
    model = replace(NISQ, idle_x=tw[1], idle_z=tw[2], idle_y=tw[3])
    A = dict(kind="adaptive", use_heralds=True, planner="chance")
    pols = {
        "Oracle (Pauli model)": PolicyConfig("o", "oracle"),
        "Oracle + margin 0.005": PolicyConfig("o", "oracle", extra={"plan_margin": 0.005}),
        "ACED": PolicyConfig("a", **A),
        "ACED + margin 0.005": PolicyConfig("a", extra={"plan_margin": 0.005}, **A),
        "ACED robust (abstention + LCB z=1)": PolicyConfig("a", extra={"abstain": True, "lcb_z": 1.0}, **A),
        "ACED robust, device-aware": PolicyConfig("a", device_range=2.5, extra={"abstain": True, "lcb_z": 1.0}, **A),
        "Tomography 10% + heralds": PolicyConfig("t", "adaptive", tomo_frac=0.1, use_heralds=True, planner="chance"),
        "DEJMPS R=3": PolicyConfig("d", "fixed", fixed_action=Action((DEJMPS_FRAME, 0, DEJMPS_FRAME))),
    }
    sc = replace(SCENARIOS[scen], T=200)
    q, params = sc.generate_physical(seed)
    rhos = [raw_pair(p["alpha"], p["n"], p["lam"], p["pz"]) for p in params]
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(pols[name], model, F_T, rng)
    rec = simulate_dm(pol, rhos, NISQ, F_T, 256, rng, gamma_idle=gamma, q_model=q)
    from aced.sim import violation_stats
    return {"gamma": gamma, "scenario": scen, "seed": seed, "policy": name,
            "goodput": float(rec["goodput"].mean()), "violation": float(rec["violation"].mean()),
            "abstain": float(rec["abstain"].mean()), **violation_stats(rec)}


def closed_loop_ext(seeds=12, procs=2, only=None):
    from multiprocessing import Pool
    names = ["Oracle (Pauli model)", "Oracle + margin 0.005", "ACED", "ACED + margin 0.005",
             "ACED robust (abstention + LCB z=1)", "ACED robust, device-aware", "Tomography 10% + heralds",
             "DEJMPS R=3"]
    if only:
        names = [n for n in names if n in only]
    tasks = [(g, s, k, n) for g in (0.01, 0.03) for s in ("jumps", "fast_drift") for k in range(seeds) for n in names]
    dst = ROOT / "results" / "physics_damping_ext.json"
    old = [r for r in json.loads(dst.read_text()) if r["policy"] not in names] if only else []
    out = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_ext_one, tasks, chunksize=1)):
            out.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                print(f"[damping] {i + 1}/{len(tasks)}", flush=True)
                dst.write_text(json.dumps(old + out))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "closed_ext_all":      # every controller, with violation stats
        closed_loop_ext()
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "closed_ext":
        closed_loop_ext()
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "openloop":
        prev = json.loads((ROOT / "results" / "physics_stress.json").read_text())
        prev["open_loop"] = open_loop()
        (ROOT / "results" / "physics_stress.json").write_text(json.dumps(prev, indent=1))
        print(json.dumps(prev["open_loop"], indent=1))
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "margin":
        prev = json.loads((ROOT / "results" / "physics_stress.json").read_text())
        import aced.policies  # noqa: F401
        rows = closed_loop()
        keep = [r for r in prev["closed_loop"] if "margin" not in r["policy"]]
        prev["closed_loop"] = keep + [r for r in rows if "margin" in r["policy"]]
        (ROOT / "results" / "physics_stress.json").write_text(json.dumps(prev, indent=1))
        sys.exit(0)
    res = {"open_loop": open_loop()}
    print(json.dumps(res["open_loop"], indent=1))
    res["closed_loop_gamma"] = 0.03
    res["closed_loop"] = closed_loop()
    (ROOT / "results" / "physics_stress.json").write_text(json.dumps(res, indent=1))
