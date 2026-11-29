"""SeQUeNCe sweep for the paper: memory coherence x link length (Python >= 3.12, SeQUeNCe 1.2).

Dimensionless picture: purification needs many pairs per memory lifetime, and
tracking needs many heralds per drift-correlation time.  We sweep the memory
coherence time T (dephasing-dominated memories) and the BSM-node distance L
(which sets both the pair rate and the classical latency) at a fixed drift
speed per unit simulated time.
Results -> results/seq_paper.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced.link import SCENARIOS  # noqa: E402
from aced.policies import Policy  # noqa: E402
from aced_seq.harness import SeqConfig, SeqHarness  # noqa: E402
from run_sequence_validation import device_model, policies  # noqa: E402

POLS = ["Omniscient until-target (DEJMPS)", "Oracle (raw state known)", "ACED", "ACED self-calibrating",
        "Tomography 10%", "DEJMPS R=3"]


def one(task):
    T2, L, scen, seed, pname, epochs = task
    cfg = SeqConfig(seed=seed, coherence_time=T2, decoherence_errors=(0.05, 0.05, 0.9), distance_m=L)
    q = replace(SCENARIOS[scen], T=epochs).generate(seed)
    pc, mode, override = policies(cfg)[pname]
    noise = override if override is not None else device_model(cfg)
    pol = Policy(pc, noise, cfg.F_target, np.random.default_rng(1000 * seed + 3)) if pc else None
    t0 = time.time()
    rec = SeqHarness(cfg, q, pol, mode).run()
    s = SeqHarness.summarize(rec)
    s.update({"T2": T2, "L": L, "scenario": scen, "seed": seed, "policy": pname, "wall_s": time.time() - t0,
              "raw_per_epoch": float(np.mean([r["raw"] for r in rec]))})
    return s


def main(seeds=3, epochs=60, procs=2):
    tasks = [(T2, L, "jumps", seed, p, epochs) for T2 in (0.03, 0.1, 1.0) for L in (2000.0, 5000.0, 10000.0)
             for seed in range(seeds) for p in POLS]
    tasks.sort(key=lambda t: t[1])            # long (short-link, high-rate) runs first
    out, t0 = [], time.time()
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=1)):
            out.append(r)
            if (i + 1) % 12 == 0 or i + 1 == len(tasks):
                print(f"[seq-paper] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                (ROOT / "results" / "seq_paper.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))
