"""Tests added in revision 5: simulator accounting, no information leakage, statistics helpers, the
best-fixed-schedule rule, the order of compensation in the narrowband model, detect-mode certification."""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aced.bell import LocalNoise  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate  # noqa: E402

NISQ = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)


def _q(T=30, seed=0):
    rng = np.random.default_rng(seed)
    q = np.array([0.9, 0.03, 0.05, 0.02]) + rng.normal(0, 0.003, (T, 4))
    q = np.clip(q, 1e-4, 1)
    return q / q.sum(1, keepdims=True)


@pytest.mark.parametrize("cfg", [
    PolicyConfig("a", "adaptive", use_heralds=True, planner="chance",
                 extra={"abstain": True, "lcb_z": 1.0, "certify": 0.05, "certify_mode": "detect", "certify_z": 2.0}),
    PolicyConfig("t", "adaptive", tomo_frac=0.1, use_heralds=True, planner="chance"),
    PolicyConfig("dr", "depthrule", tomo_frac=6 / 256, extra={"margin": 0.02, "forget": 0.97}),
])
def test_simulator_accounting(cfg):
    rng = np.random.default_rng(1)
    r = simulate(Policy(cfg, NISQ, 0.95, rng), _q(), NISQ, 0.95, 256, rng)
    assert np.all(r["goodput"] <= r["yield"] + 1e-12)
    assert np.all((r["goodput"] == 0) | (r["F_out"] >= 0.95))
    assert np.all(r["violation"] <= (r["n_out"] > 0))
    assert np.all(r["overhead"] >= 0) and np.all(r["overhead"] < 1)
    ab = r["abstain"] > 0
    assert np.all(r["n_out"][ab] == 0) and np.all(r["goodput"][ab] == 0)


def test_only_oracle_and_static_read_the_true_state():
    """q_true_now (set by the simulator) may be read only in the oracle and static branches of Policy.plan."""
    import aced.policies as P
    src = inspect.getsource(P.Policy)
    tree = ast.parse(src)
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "q_true_now"
             and isinstance(n.ctx, ast.Load)]
    assert len(reads) == 2
    plan_src = inspect.getsource(P.Policy.plan)
    for line in plan_src.splitlines():
        if "q_true_now" in line:
            assert "_best_for_states" in line
    assert plan_src.count("q_true_now") == 2
    assert 'c.kind == "static"' in plan_src and 'c.kind == "oracle"' in plan_src


def test_holm_and_bootstrap_helpers():
    from make_rev4 import boot_p_below, holm
    adj = holm([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2])
    p, ub = boot_p_below(np.full(40, 0.02), n=2000)
    assert p <= 1 / 2000 * 2 and ub == pytest.approx(0.02)
    p, _ = boot_p_below(np.random.default_rng(0).uniform(0.05, 0.25, 40), n=2000)
    assert p > 0.3


def test_best_fixed_rule_prefers_safe_schedule():
    from run_confirm_extra import MARGINS  # noqa: F401  (module imports cleanly)
    fx = [(True, 10.0, "DEJMPS R=3"), (False, 20.0, "DEJMPS R=2"), (True, 12.0, "DEJMPS R=1")]
    safe = [x for x in fx if x[0]]
    assert max(safe or fx, key=lambda x: x[1])[2] == "DEJMPS R=1"
    fx = [(False, 10.0, "a"), (False, 20.0, "b")]
    assert max([x for x in fx if x[0]] or fx, key=lambda x: x[1])[2] == "b"


def test_narrowband_compensation_before_storage_keeps_dephasing_axis():
    import run_narrowband as nb
    q, over = nb.link_states("slow_drift", 400, "ideal")
    assert over == 0
    # ideal compensation before storage: only depolarization (X = Y) and dephasing along Z remain
    assert np.allclose(q[:, 1], q[:, 3], atol=1e-12)
    assert np.all(q[:, 2] >= q[:, 1] - 1e-12)


def test_detect_mode_blocks_then_recovers():
    pol = Policy(PolicyConfig("c", "adaptive", use_heralds=True, planner="chance",
                              extra={"certify": 0.05, "certify_mode": "detect", "certify_z": 2.0,
                                     "certify_forget": 0.9}),
                 NISQ, 0.95, np.random.default_rng(3))
    m = 2 * NISQ.pm * (1 - NISQ.pm)

    def feed(F_true, F_pred, rounds):
        s = (1 + 2 * F_true) / 3
        for _ in range(rounds):
            nb = 100
            kb = int(round(nb * (s * (1 - m) + (1 - s) * m)))
            pol._certify({"counts": {b: (nb, kb) for b in "ZXY"}, "F_pred": F_pred})
    feed(0.85, 0.96, 40)
    assert pol.cert_block
    feed(0.96, 0.96, 200)
    assert not pol.cert_block and pol.cert_margin == 0.0
