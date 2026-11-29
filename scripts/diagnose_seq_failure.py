"""Diagnosis of the failing device-aware SeQUeNCe run (T2 = 1 s, L = 2 km, jump scenario, seed 0).

Re-runs that run and records, per epoch, the posterior mean fidelity, the true raw fidelity, the trace
distance between posterior mean and true state, the posterior device factors (p_glob, p_m), the depth
and the delivered / good pairs. Also runs the same seed with frame coverage every 5 epochs.
Results -> results/seq_failure_diagnosis.json      [Python >= 3.12, SeQUeNCe 1.2]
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
from aced.policies import Policy  # noqa: E402
from aced_seq.harness import SeqConfig, SeqHarness  # noqa: E402
from run_sequence_validation import device_model, policies  # noqa: E402


def trace(pname, seed=0, T2=1.0, L=2000.0):
    cfg = SeqConfig(seed=seed, coherence_time=T2, decoherence_errors=(0.05, 0.05, 0.9), distance_m=L)
    q = replace(SCENARIOS["jumps"], T=60).generate(seed)
    pc, mode, _ = policies(cfg)[pname]
    pol = Policy(pc, device_model(cfg), cfg.F_target, np.random.default_rng(1000 * seed + 3))
    post = []
    orig = pol.observe

    def obs(o):
        orig(o)
        dev = pol.pf.device_estimate()
        post.append({"F_post": float(pol.pf.mean()[0]), "dev": None if dev is None else [float(x) for x in dev[:2]]})
    pol.observe = obs
    rec = SeqHarness(cfg, q, pol, mode).run()
    rows = []
    for t, r in enumerate(rec):
        rows.append({"t": t, "F_true": float(q[t, 0]), "est_err": r["est_err"], "depth": r["depth"],
                     "delivered": r["delivered"], "good": r["good"], **(post[t] if t < len(post) else {})})
    bad = [x for x in rows if x["delivered"] > x["good"]]
    good = [x for x in rows if x["delivered"] > 0 and x["delivered"] == x["good"] and x["t"] >= 5]
    s = SeqHarness.summarize(rec)
    return {"policy": pname, "rows": rows, "viol": (s["delivered"] - s["good"]) / max(1, s["delivered"]),
            "est_err_bad": float(np.mean([x["est_err"] for x in bad])) if bad else None,
            "est_err_good": float(np.mean([x["est_err"] for x in good])) if good else None,
            "F_post_bad": float(np.mean([x["F_post"] for x in bad])) if bad else None,
            "F_true_bad": float(np.mean([x["F_true"] for x in bad])) if bad else None,
            "pm_factor_bad": float(np.mean([x["dev"][1] for x in bad if x.get("dev")])) if bad else None,
            "depth_bad": float(np.mean([x["depth"] for x in bad])) if bad else None}


if __name__ == "__main__":
    out = [trace(p) for p in ("ACED self-calibrating", "ACED self-calibrating, coverage 1/5")]
    (ROOT / "results" / "seq_failure_diagnosis.json").write_text(json.dumps(out, indent=1))
    for o in out:
        print({k: v for k, v in o.items() if k != "rows"})
