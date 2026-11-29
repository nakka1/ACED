"""Paper-grade synthetic benchmark (NISQ device, drifting anisotropic link).

Experiments
  main        : 5 scenarios x SEEDS seeds x all policies (N=256, F*=0.95, T=400)
  sensitivity : ACED hyper-parameters (delta, particles, planning samples,
                rejuvenation, drift-step prior) on fast_drift + jumps
  budget      : pairs per epoch N in {32..4096}: goodput and tracking error
Results -> results/paper_<exp>.json  (one record per run; p_ok/ok kept for calibration)
Usage: python scripts/run_paper_benchmark.py main,sensitivity,budget --seeds 12 --procs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aced.bell import DEJMPS_FRAME, LocalNoise  # noqa: E402
from aced.link import ALL_SCENARIOS, SCENARIOS  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402

NISQ = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
F_TARGET = 0.95
D = DEJMPS_FRAME


def zoo():
    A = dict(kind="adaptive", planner="chance")
    return {
        # references
        "Oracle": PolicyConfig("Oracle", "oracle"),
        "Oracle (DEJMPS frames)": PolicyConfig("OracleD", "oracle", space="dejmps"),
        # ACED
        "ACED": PolicyConfig("ACED", use_heralds=True, **A),
        "ACED (device-aware)": PolicyConfig("ACEDj", use_heralds=True, device_range=2.5, **A),
        # ACED ablations
        "ACED: DEJMPS frames only": PolicyConfig("abl1", space="dejmps", use_heralds=True, **A),
        "ACED: risk-neutral": PolicyConfig("abl2", "adaptive", use_heralds=True, planner="bayes"),
        "ACED: fixed drift step": PolicyConfig("abl3", use_heralds=True, pf_step=0.05, **A),
        # estimation from sacrificed pairs, same Bayesian decision rule
        "Tomography 5%": PolicyConfig("t5", tomo_frac=0.05, **A),
        "Tomography 10%": PolicyConfig("t10", tomo_frac=0.10, **A),
        "Tomography 20%": PolicyConfig("t20", tomo_frac=0.20, **A),
        "Tomography 10% (DEJMPS frames)": PolicyConfig("t10d", space="dejmps", tomo_frac=0.10, **A),
        "Probes 10% (Bayesian)": PolicyConfig("p10", probe_frac=0.10, **A),
        "Probes 20% (Bayesian)": PolicyConfig("p20", probe_frac=0.20, **A),
        # Disti-Mator-style plug-in (dedicated probes, closed-form inversion, no uncertainty)
        "Disti-Mator plug-in (10%, W=20)": PolicyConfig("dm1", "distimator", probe_frac=0.10,
                                                        extra={"window": 20}),
        "Disti-Mator plug-in (20%, W=50)": PolicyConfig("dm2", "distimator", probe_frac=0.20,
                                                        extra={"window": 50}),
        # in-band distimation (Casapao et al. 2026 roadmap): estimation from the productive protocol's
        # own first-round heralds, first frame cycled over the three undetected errors
        "Distimation in-band (W=21)": PolicyConfig("dib1", "distimator_inband", extra={"window": 21}),
        "Distimation in-band (W=60)": PolicyConfig("dib2", "distimator_inband", extra={"window": 60}),
        "ACED, first frame cycled": PolicyConfig("acyc", use_heralds=True, extra={"cycle_first_frame": True}, **A),
        # revision: abstention, conservative feasibility, hybrid tomography, frame coverage
        "ACED + abstention": PolicyConfig("aabs", use_heralds=True, extra={"abstain": True}, **A),
        "ACED + LCB (z=1)": PolicyConfig("alcb1", use_heralds=True, extra={"lcb_z": 1.0}, **A),
        "ACED + LCB (z=1.645)": PolicyConfig("alcb2", use_heralds=True, extra={"lcb_z": 1.645}, **A),
        "ACED + LCB (z=1), M=512": PolicyConfig("alcb3", use_heralds=True, n_plan=512, extra={"lcb_z": 1.0}, **A),
        "ACED robust (abstention + LCB z=1)": PolicyConfig("arob", use_heralds=True,
                                                            extra={"abstain": True, "lcb_z": 1.0}, **A),
        "Tomography 10% + heralds": PolicyConfig("t10h", tomo_frac=0.10, use_heralds=True, **A),
        "ACED + periodic tomography": PolicyConfig("aper", use_heralds=True,
                                                   extra={"tomo_every": 20, "tomo_burst": 0.10}, **A),
        "ACED + frame coverage (1/20)": PolicyConfig("acov20", use_heralds=True, extra={"coverage_every": 20}, **A),
        "ACED + frame coverage (1/5)": PolicyConfig("acov5", use_heralds=True, extra={"coverage_every": 5}, **A),
        # revision 2: risk-neutral diagnosis, other decision rules and filters, control latency
        "ACED: risk-neutral, M=512": PolicyConfig("abl2m", "adaptive", use_heralds=True, planner="bayes", n_plan=512),
        "ACED: risk-neutral, R>=1": PolicyConfig("abl2r", "adaptive", use_heralds=True, planner="bayes",
                                                 extra={"min_depth": 1}),
        "ACED: Thompson sampling": PolicyConfig("thom", "adaptive", use_heralds=True, planner="thompson"),
        "EKF + chance planner (step 0.05)": PolicyConfig("ekf", use_heralds=True, pf_step=0.05,
                                                         extra={"filter": "ekf"}, **A),
        "ACED: one-epoch planning delay": PolicyConfig("adel", use_heralds=True, extra={"plan_delay": 1}, **A),
        "Oracle (R<=4)": PolicyConfig("Oracle4", "oracle", rmax=4),
        # revision 4: simple adaptive depth baseline and the pre-specified deployable configuration
        # (frozen in paper/ANALYSIS_PLAN.md after tuning on seeds 0-5; results/deploy_tuning.json)
        "Depth rule (tomography 2%)": PolicyConfig("dr", "depthrule", tomo_frac=6 / 256,
                                                   extra={"margin": 0.02, "forget": 0.97}),
        "ACED-deploy": PolicyConfig("deploy", use_heralds=True,
                                    extra={"lcb_z": 1.0, "abstain": True, "coverage_every": 5, "certify": 0.05,
                                           "certify_mode": "detect", "certify_z": 2.0}, **A),
        "ACED (R<=4)": PolicyConfig("ACED4", use_heralds=True, rmax=4, **A),
        # open loop
        "Static calibration": PolicyConfig("static", "static"),
        "DEJMPS R=2": PolicyConfig("d2", "fixed", fixed_action=Action((D, 0))),
        "DEJMPS R=3": PolicyConfig("d3", "fixed", fixed_action=Action((D, 0, D))),
    }


def run(task):
    exp, scen, seed, pname, cfg_over, N = task
    cfg = zoo()[pname]
    if cfg_over:
        extra = dict(cfg.extra)
        extra.update(cfg_over.pop("extra", {}))
        cfg = replace(cfg, extra=extra, **cfg_over)
    sc = ALL_SCENARIOS[scen]
    q = sc.generate(seed)
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(cfg, NISQ, F_TARGET, rng)
    t0 = time.time()
    r = simulate(pol, q, NISQ, F_TARGET, N, rng)
    deliv = r["n_out"] > 0
    out = {"exp": exp, "scenario": scen, "seed": seed, "policy": pname, "override": task[4] and str(task[4]),
           "N": N, "goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
           "F_out": float(r["F_out"].mean()), "depth": float(r["depth"].mean()),
           "overhead": float(r["overhead"].mean()),
           "est_err": float(np.nanmean(r["est_err"][50:])) if np.isfinite(r["est_err"]).any() else None,
           "runtime_s": time.time() - t0}
    out["abstain"] = float(r["abstain"].mean())
    viol_ep = r["violation"] > 0
    out["shortfall"] = (F_TARGET - r["F_out"][viol_ep]).round(5).tolist()      # severity of violations
    out["goodput_abs"] = float(r["goodput"].mean())
    out.update(violation_stats(r))
    xe = np.stack([r["xerr_X"], r["xerr_Z"], r["xerr_Y"]], axis=1)[50:]          # columns: u = X(1), Z(2), Y(3)
    u1 = r["u1"][50:].astype(int)
    if np.isfinite(xe).any():
        col = {1: 0, 2: 1, 3: 2}
        meas = [xe[t, col[u]] for t, u in enumerate(u1) if u in col]
        unmeas = [np.mean([xe[t, c] for c in range(3) if c != col[u]]) for t, u in enumerate(u1) if u in col]
        out["xerr_measured"] = float(np.nanmean(meas)) if meas else None
        out["xerr_unmeasured"] = float(np.nanmean(unmeas)) if unmeas else None
        out["u_usage"] = {lab: float(np.mean(u1 == u)) for u, lab in ((1, "X"), (2, "Z"), (3, "Y"))}
    if cfg.kind == "adaptive":
        out["p_ok"] = r["p_ok"][deliv].round(3).tolist()
        out["ok"] = (r["F_out"][deliv] >= F_TARGET).astype(int).tolist()
    if seed == 0 and exp == "main":
        out["series"] = {k: r[k].round(4).tolist() for k in ("goodput", "F_out", "depth", "p_ok")}
    return out


SEED0 = 0


def tasks_main(seeds):
    return [("main", s, seed, p, None, 256) for s in SCENARIOS for seed in range(SEED0, SEED0 + seeds) for p in zoo()]


def tasks_sensitivity(seeds):
    grid = [("delta", {"delta": d}) for d in (0.02, 0.05, 0.1, 0.2)] + \
           [("particles", {"pf_particles": k}) for k in (300, 1000, 3000)] + \
           [("plan samples", {"n_plan": k}) for k in (32, 128, 512)] + \
           [("rejuvenation", {"pf_rejuvenate": r}) for r in (0.0, 0.01, 0.05)] + \
           [("fixed step", {"pf_step": s}) for s in (0.02, 0.05, 0.15)]
    out = []
    for name, over in grid:
        for s in ("fast_drift", "jumps"):
            for seed in range(seeds):
                out.append(("sens:" + name, s, seed, "ACED", dict(over), 256))
    for s in ("fast_drift", "jumps"):
        for seed in range(seeds):
            out.append(("sens:ref", s, seed, "Oracle", None, 256))
    return out


def tasks_budget(seeds):
    pols = ["Oracle", "ACED", "ACED (device-aware)", "Tomography 10%", "Probes 10% (Bayesian)",
            "ACED, first frame cycled", "ACED + frame coverage (1/5)"]
    return [("budget", s, seed, p, None, N) for s in ("fast_drift", "diurnal", "slow_drift")
            for N in (32, 64, 128, 256, 512, 1024, 2048, 4096) for seed in range(seeds) for p in pols]


def _init_worker(target, seed0):
    """Workers must see the command-line target and seed offset also under the 'spawn' start method
    (macOS, Windows), where module globals are re-imported with their defaults."""
    global F_TARGET, SEED0
    F_TARGET, SEED0 = target, seed0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", default="main")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--policies", default="", help="';'-separated subset; results are merged into the existing file")
    ap.add_argument("--target", type=float, default=None, help="fidelity target (default 0.95)")
    ap.add_argument("--seed0", type=int, default=0, help="first seed (held-out seeds: 100)")
    ap.add_argument("--tag", default="", help="output file suffix, e.g. holdout or target0.93")
    a = ap.parse_args()
    global F_TARGET, SEED0
    if a.target is not None:
        F_TARGET = a.target
    SEED0 = a.seed0
    for e in a.which.split(","):
        seeds = a.seeds if e == "main" else max(4, a.seeds // 2)
        tasks = {"main": tasks_main, "sensitivity": tasks_sensitivity, "budget": tasks_budget}[e](seeds)
        # expensive first
        if a.policies:
            keep = set(a.policies.split(";"))
            tasks = [t for t in tasks if t[3] in keep or (t[3] == "Oracle" and e != "main")]
        tasks.sort(key=lambda t: zoo()[t[3]].kind not in ("adaptive", "distimator"))
        res, t0 = [], time.time()
        with Pool(a.procs, initializer=_init_worker, initargs=(F_TARGET, SEED0)) as pool:
            for i, r in enumerate(pool.imap_unordered(run, tasks, chunksize=1)):
                res.append(r)
                if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                    print(f"[{e}] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                    part = f"paper_{e}{a.tag}_partial.json" if a.policies else f"paper_{e}{a.tag}.json"
                    (ROOT / "results" / part).write_text(json.dumps(res))
        dst = ROOT / "results" / f"paper_{e}{a.tag}.json"
        if a.policies and dst.exists():
            old = json.loads(dst.read_text())
            done = {r["policy"] for r in res}
            res = [r for r in old if r["policy"] not in done] + res
        for r in res:
            r.setdefault("F_target", F_TARGET)
        dst.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
