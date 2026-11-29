"""Risk-goodput frontier on held-out seeds 100-111 (four drifting scenarios).

ACED at risk levels delta in {0.02, 0.05, 0.1, 0.2}; tomography + heralds with 3, 6, 12 or 27 sacrificed
pairs per epoch of 256 at delta = 0.1, and with 6 or 27 pairs at the other risk levels. Every run records
the per-epoch, per-delivering-epoch and per-pair violation rates.
Results -> results/frontier.json
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import run_paper_benchmark as rb  # noqa: E402

SCEN = ("slow_drift", "fast_drift", "jumps", "diurnal")
SEEDS = range(100, 112)
DELTAS = (0.02, 0.05, 0.1, 0.2)


def configs():
    out = [("Oracle", "Oracle", None)]
    for d in DELTAS:
        out.append((f"ACED, delta={d}", "ACED", {"delta": d}))
    for n in (3, 6, 12, 27):
        out.append((f"Tomo+heralds {n} pairs, delta=0.1", "Tomography 10% + heralds", {"tomo_frac": n / 256}))
    for n in (6, 27):
        for d in DELTAS:
            if d != 0.1:
                out.append((f"Tomo+heralds {n} pairs, delta={d}", "Tomography 10% + heralds",
                            {"tomo_frac": n / 256, "delta": d}))
    return out


def one(task):
    label, base, over, scen, seed = task
    r = rb.run(("frontier", scen, seed, base, dict(over) if over else None, 256))
    r["config"] = label
    r.pop("p_ok", None), r.pop("ok", None), r.pop("series", None)
    return r


if __name__ == "__main__":
    tasks = [(l, b, o, s, k) for (l, b, o) in configs() for s in SCEN for k in SEEDS]
    tasks.sort(key=lambda t: t[1] == "Oracle")
    out, t0 = [], time.time()
    dst = ROOT / "results" / "frontier.json"
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            out.append(r)
            if (i + 1) % 60 == 0 or i + 1 == len(tasks):
                print(f"[frontier] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                dst.write_text(json.dumps(out))
