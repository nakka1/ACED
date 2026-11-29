"""Map the drift of each link scenario to (i) the filter's coordinates and (ii) physical time.

(i) The particle filter models drift as a Gaussian random walk in additive-log-ratio coordinates
    y = log(q[1:]/q[0]) with a per-particle step eta, log-uniform on [0.005, 0.4]. For each scenario
    we report the per-epoch increments of y along the true trajectory: rms per component, 99th
    percentile, maximum, and the fraction of increments larger than 0.4 (outside the step prior).
(ii) The axis random walk with per-component step s has an rms angular step of about sqrt(2) s, so
    the axis decorrelates (rms angle 1 rad) after k = 1 / (2 s^2) epochs. Given a decorrelation time
    tau_c, the epoch length is tau_c / k.
Results -> results/drift_mapping.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced.link import SCENARIOS  # noqa: E402
from run_robustness import heavy_tail_link  # noqa: E402

ETA_MAX = 0.4


def alr(q):
    q = np.clip(q, 1e-12, 1)
    return np.log(q[:, 1:] / q[:, :1])


def stats(qs):
    d = np.concatenate([np.diff(alr(q), axis=0).ravel() for q in qs])
    a = np.abs(d)
    return {"rms": float(np.sqrt(np.mean(d ** 2))), "p99": float(np.quantile(a, 0.99)), "max": float(a.max()),
            "frac_above_eta_max": float(np.mean(a > ETA_MAX))}


def main(seeds=12):
    gens = {k: (lambda s, sc=v: sc.generate(s)) for k, v in SCENARIOS.items()}
    gens["fast_drift_x2"] = lambda s: replace(SCENARIOS["fast_drift"], axis_step=0.2).generate(s)
    gens["frequent_jumps"] = lambda s: replace(SCENARIOS["jumps"], jump_rate=1 / 15).generate(s)
    gens["heavy_tail"] = lambda s: heavy_tail_link(s)
    out = {k: stats([g(s) for s in range(seeds)]) for k, g in gens.items()}
    steps = {"slow_drift": 0.03, "fast_drift": 0.10, "fast_drift_x2": 0.20}
    for k, s in steps.items():
        out[k]["decorrelation_epochs"] = 1 / (2 * s ** 2)
    out["jumps"]["mean_epochs_between_jumps"] = 80
    out["frequent_jumps"]["mean_epochs_between_jumps"] = 15
    out["diurnal"]["period_epochs"] = 200
    (ROOT / "results" / "drift_mapping.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})


if __name__ == "__main__":
    main()
