"""SeQUeNCe runs added in the revision (Python >= 3.12, SeQUeNCe 1.2).

A. Closed-loop validation (Table III): seeds 3-5 for the main controllers and seeds 0-5 for the
   new ones (robust device-aware ACED, tomography + heralds). Merged into results/seq_closedloop.json.
B. (T2, L) sweep: the robust device-aware ACED in every cell, seeds 0-2. Merged into results/seq_paper.json.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from run_sequence_validation import REGIMES, closed_one  # noqa: E402
from run_sequence_paper import one as sweep_one  # noqa: E402

MAIN = ["Oracle (raw state known)", "ACED", "ACED self-calibrating", "Tomography 10%"]
NEW = ["ACED robust, device-aware", "Tomography 10% + heralds"]


def run_a(procs=2):
    tasks = [(reg, sc, seed, p, 100) for reg in REGIMES for sc in ("fast_drift", "jumps", "diurnal")
             for p in MAIN + NEW for seed in (range(3, 6) if p in MAIN else range(6))]
    dst = ROOT / "results" / "seq_closedloop.json"
    old = json.loads(dst.read_text())
    have = {(r["regime"], r["scenario"], r["seed"], r["policy"]) for r in old}
    tasks = [t for t in tasks if (t[0], t[1], t[2], t[3]) not in have]
    out = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(closed_one, tasks, chunksize=1)):
            out.append(r)
            if (i + 1) % 9 == 0 or i + 1 == len(tasks):
                print(f"[seq-rev A] {i + 1}/{len(tasks)}", flush=True)
                dst.write_text(json.dumps(old + out))


def run_b(procs=2):
    tasks = [(T2, L, "jumps", seed, "ACED robust, device-aware", 60) for T2 in (0.03, 0.1, 1.0)
             for L in (2000.0, 5000.0, 10000.0) for seed in range(3)]
    tasks.sort(key=lambda t: t[1])
    dst = ROOT / "results" / "seq_paper.json"
    old = json.loads(dst.read_text())
    old = [r for r in old if r["policy"] != "ACED robust, device-aware"]
    out = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(sweep_one, tasks, chunksize=1)):
            out.append(r)
            print(f"[seq-rev B] {i + 1}/{len(tasks)}", flush=True)
            dst.write_text(json.dumps(old + out))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    if "b" in which:
        run_b()
    if "a" in which:
        run_a()
