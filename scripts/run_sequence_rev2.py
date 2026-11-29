"""SeQUeNCe runs of the second revision (Python >= 3.12, SeQUeNCe 1.2), all with the current code.

A. Closed loop (Table VI): every controller, seeds 0-5 in both regimes and three drift scenarios, so
   that all rows are paired over the same 18 runs per regime -> results/seq_closedloop_v2.json
B. (T2, L) sweep: seeds 0-5 per cell, including the one-sided device prior -> results/seq_paper_v2.json
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced_seq.harness import SeqConfig  # noqa: E402
from run_sequence_paper import one as sweep_one  # noqa: E402
from run_sequence_validation import REGIMES, closed_one, policies  # noqa: E402

SWEEP_POLS = ["Omniscient until-target (DEJMPS)", "Oracle (raw state known)", "ACED", "ACED self-calibrating",
              "ACED self-calibrating, floor", "ACED robust, device-aware", "ACED robust, device-aware, floor",
              "Tomography 10%", "DEJMPS R=3"]


def run(tasks, fn, dst, tag, procs=2):
    old = json.loads(dst.read_text()) if dst.exists() else []
    key = (lambda r: (r.get("regime", r.get("T2")), r.get("scenario"), r.get("L"), r["seed"], r["policy"]))
    have = {key(r) for r in old}
    out = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            out.append(r)
            if (i + 1) % 9 == 0 or i + 1 == len(tasks):
                print(f"[{tag}] {i + 1}/{len(tasks)}", flush=True)
                dst.write_text(json.dumps([r for r in old if key(r) not in {key(o) for o in out}] + out))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    if "c" in which:          # frame coverage for the device-aware variant (diagnosis of the sweep failure)
        pol = "ACED self-calibrating, coverage 1/5"
        tasks = [(reg, sc, seed, pol, 100) for reg in REGIMES for sc in ("fast_drift", "jumps", "diurnal")
                 for seed in range(6)]
        run(tasks, closed_one, ROOT / "results" / "seq_closedloop_v2.json", "seq-v2 C/A")
        tasks = [(T2, L, "jumps", seed, pol, 60) for T2 in (0.03, 0.1, 1.0) for L in (2000.0, 5000.0, 10000.0)
                 for seed in range(6)]
        tasks.sort(key=lambda t: t[1])
        run(tasks, sweep_one, ROOT / "results" / "seq_paper_v2.json", "seq-v2 C/B")
    if "a" in which:
        tasks = [(reg, sc, seed, p, 100) for reg in REGIMES for sc in ("fast_drift", "jumps", "diurnal")
                 for seed in range(6) for p in policies(SeqConfig())]
        run(tasks, closed_one, ROOT / "results" / "seq_closedloop_v2.json", "seq-v2 A")
    if "b" in which:
        tasks = [(T2, L, "jumps", seed, p, 60) for T2 in (0.03, 0.1, 1.0) for L in (2000.0, 5000.0, 10000.0)
                 for seed in range(6) for p in SWEEP_POLS]
        tasks.sort(key=lambda t: t[1])
        run(tasks, sweep_one, ROOT / "results" / "seq_paper_v2.json", "seq-v2 B")
