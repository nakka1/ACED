import numpy as np

from aced.bell import (DEJMPS_FRAME, IDX, LocalNoise, N_FRAMES, apply_frame, distill_round,
                       undetected_error, werner)
from aced.filter import ParticleFilter
from aced.planner import evaluate_actions, evaluate_actions_fast_full, full_actions
from aced.policies import PROBE_FRAMES


def test_dejmps_closed_form():
    # DEJMPS notation: A=Phi+, B=Psi-, C=Psi+, D=Phi-
    q = np.array([0.8, 0.07, 0.05, 0.08])            # (I, X=Psi+, Z=Phi-, Y=Psi-)
    A, C, D, B = q
    N = (A + B) ** 2 + (C + D) ** 2
    out, p = distill_round(q, DEJMPS_FRAME)
    dej = apply_frame(out, DEJMPS_FRAME)              # DEJMPS never rotates back
    assert np.isclose(p, N)
    assert np.isclose(dej[0], (A**2 + B**2) / N)      # A'
    assert np.isclose(dej[3], 2 * C * D / N)          # B' (Psi-)
    assert np.isclose(dej[1], (C**2 + D**2) / N)      # C' (Psi+)
    assert np.isclose(dej[2], 2 * A * B / N)          # D' (Phi-)


def test_bbpssw_closed_form():
    F = 0.83
    out, p = distill_round(werner(F), 0, twirl=True)
    e = (1 - F) / 3
    num = F**2 + e**2
    den = F**2 + 2 * F * e + 5 * e**2
    assert np.isclose(out[0], num / den)
    assert np.isclose(p, den)


def test_herald_identifiability():
    """p_k = (A + e_k)^2 + (1 - A - e_k)^2 for the frame leaving e_k undetected."""
    q = np.array([0.82, 0.03, 0.11, 0.04])
    xs = []
    for f in PROBE_FRAMES:
        _, p = distill_round(q, f)
        k = undetected_error(f)
        assert np.isclose(p, (q[0] + q[k]) ** 2 + (1 - q[0] - q[k]) ** 2)
        xs.append(0.5 + 0.5 * np.sqrt(2 * p - 1))    # root > 1/2
    A = (sum(xs) - 1) / 2
    assert np.isclose(A, q[0])


def test_frames_preserve_state_norm_and_fidelity_ranking():
    q = np.array([0.85, 0.02, 0.10, 0.03])
    Fs = {undetected_error(f): distill_round(q, f)[0][0] for f in range(N_FRAMES)}
    # leaving the smallest error undetected is best, the largest is worst
    assert Fs[IDX["X"]] > Fs[IDX["Y"]] > Fs[IDX["Z"]]
    assert Fs[IDX["Z"]] < q[0]    # wrong frame makes the pair *worse*


def test_fast_planner_matches_generic():
    rng = np.random.default_rng(0)
    Q = rng.dirichlet([15, 1, 1, 1], size=5)
    noise = LocalNoise(1e-3, 1e-2, 1e-2, 1e-3)
    acts = full_actions(2)
    F1, Y1 = evaluate_actions(Q, acts, noise)
    F2, Y2 = evaluate_actions_fast_full(Q, 2, noise)
    assert np.allclose(F1, F2) and np.allclose(Y1, Y2)


def test_filter_learns_static_state_from_heralds():
    rng = np.random.default_rng(4)
    noise = LocalNoise(1e-3, 1e-2, 1e-2)
    q = np.array([0.86, 0.02, 0.09, 0.03])
    pf = ParticleFilter(noise, n_particles=3000, step=0.01, rng=rng)
    for t in range(60):
        pf.predict()
        probes = []
        for f in PROBE_FRAMES:
            _, p = distill_round(q, f, noise)
            probes.append((f, 100, rng.binomial(100, p)))
        pf.update_probes(probes)
    assert 0.5 * np.abs(pf.mean() - q).sum() < 0.02


def test_inband_schedules_respect_first_frame_cycle():
    """In-band distimation and the cycled ACED variant must run the scheduled first-round frame."""
    from dataclasses import replace
    from aced.link import SCENARIOS
    from aced.policies import PROBE_FRAMES, Policy, PolicyConfig
    from aced.sim import simulate
    noise = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
    q = replace(SCENARIOS["slow_drift"], T=12).generate(0)
    for cfg in (PolicyConfig("dib", "distimator_inband", extra={"window": 21}),
                PolicyConfig("acyc", "adaptive", use_heralds=True, planner="chance", n_plan=32, pf_particles=200,
                             extra={"cycle_first_frame": True})):
        rng = np.random.default_rng(0)
        pol = Policy(cfg, noise, 0.95, rng)
        firsts = []
        orig = pol.plan

        def spy(t, _orig=orig):
            p = _orig(t)
            firsts.append(p.action.frames[0])
            return p
        pol.plan = spy
        simulate(pol, q, noise, 0.95, 128, rng)
        assert firsts == [PROBE_FRAMES[t % 3] for t in range(12)]


def test_wilson_lower_bound_and_abstention():
    from dataclasses import replace
    from aced.link import SCENARIOS
    from aced.policies import Policy, PolicyConfig
    from aced.sim import simulate
    lb = Policy._wilson_lower(np.array([1.0, 0.9, 0.5]), 128, 1.645)
    assert np.all(lb < np.array([1.0, 0.9, 0.5])) and lb[0] > 0.95
    # unreachable target: an abstaining controller never delivers, yet keeps collecting heralds
    noise = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
    q = replace(SCENARIOS["static"], T=6).generate(0)
    rng = np.random.default_rng(1)
    pol = Policy(PolicyConfig("a", "adaptive", use_heralds=True, planner="chance", n_plan=32, pf_particles=200,
                              extra={"abstain": True}), noise, 0.9999, rng)
    rec = simulate(pol, q, noise, 0.9999, 128, rng)
    assert rec["abstain"].all() and rec["violation"].sum() == 0 and rec["n_out"].sum() == 0
    assert np.all(rec["depth"] >= 1)
