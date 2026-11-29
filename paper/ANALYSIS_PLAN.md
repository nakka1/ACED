# Pre-specified analysis plan for the confirmatory runs

(Originally titled "Pre-registration"; renamed in revision 6.)
This plan was frozen in the project repository, together with code hashes, before the confirmatory runs.
It was not deposited in a public registry beforehand, so its timing rests on the project record and not on an external timestamp.
The code files as they were at freezing time are kept in `paper/frozen_code/` for the two files edited afterwards.
Their SHA-256 hashes match the list in Section 5; the other six frozen files are unchanged.

Frozen on 2026-09-24T00:58-03:00, before any run on seeds 200–211, 300–305 or 400–411.
These seeds had never been used for design, tuning or reporting.
The SHA-256 hashes of the code at freezing time are listed at the end of this file.
Any later change to the code listed there is reported in the paper as a deviation.

## 1. Frozen configurations

The tuning was done on development seeds 0–5 (`results/deploy_tuning.json`).

### ACED-deploy

| Setting | Value |
|---|---|
| Filter | Particle filter driven by the heralds of the productive protocol |
| Planner | Chance-constrained planner, δ = 0.10, M = 128 |
| Lower bound | LCB with z = 1 on P̂ok |
| Abstention | On |
| Frame coverage | Every 5th epoch |
| Certification | 5% of delivered pairs, measured in random bases (withheld pairs when abstaining) |
| Certification mode | Detect-then-correct, z = 2: the margin applies only once the shortfall is significant; delivery is blocked while the significant shortfall exceeds the cap |
| Device model | Nominal; no device-aware prior |

In the tuning, this candidate had the smallest worst-case violation rate among the deployable variants:

| Setting | Violation rate | Goodput vs. plain ACED |
|---|---|---|
| Realistic regime, F\* = 0.95 | 0.6% | 94% |
| Realistic regime, F\* = 0.97 | 0.5% | 94% |
| Stress regime, F\* = 0.95 | 2.5% | 90% |

### Depth rule, the simple adaptive baseline

- Tomography on 6 of 256 pairs, forgotten exponentially with factor 0.97.
- Readout-corrected Pauli error rates are inverted into Bell weights.
- It chooses the shallowest DEJMPS schedule, R ≤ 3, whose predicted fidelity is at least F\* + 0.02.
- This is the best-goodput setting whose violation rate stayed within δ = 0.10 at nominal device noise in all tuning settings. The grid was margin ∈ {0.01, 0.02, 0.03} × forget ∈ {0.9, 0.97}.

### Unchanged configurations

- ACED: as in the main benchmark.
- Tomography 2% + heralds: 6 of 256 pairs, as in the frontier study.
- Oracle.
- DEJMPS R = 1, 2, 3.

## 2. Primary hypotheses

The primary test set is `scripts/run_confirm.py main`:

- seeds 200–211;
- links: stress (p ≈ 0.09) and realistic (p = 0.0075) regimes, each with the slow-drift, fast-drift, jumps and diurnal scenarios;
- targets F\* ∈ {0.95, 0.97}.

This gives four cells (regime × target), each with 48 runs (4 scenarios × 12 seeds).

**H1 (risk).** In each cell, the per-epoch violation rate of ACED-deploy, pooled over the 48 runs, is at most δ = 0.10.
- Test: one-sided test of the mean of the per-run rates against 0.10.
- Standard error: cluster bootstrap over runs, 10,000 resamples.
- p-value: the fraction of bootstrap means, recentred to 0.10, that are at or below the observed mean.

**H2 (value of the loop).** In each cell, ACED-deploy has a higher mean goodput than the depth rule.
- Test: paired one-sided Wilcoxon signed-rank test over the 48 runs.

**Multiplicity.** The eight tests (H1 and H2 in four cells) form one family. They are corrected with Holm's method at α = 0.05.

## 3. Secondary and descriptive analyses (no confirmatory claims)

- For every policy: goodput as a fraction of the oracle, with bootstrap 95% CIs, and ACED-deploy versus ACED and Tomography 2% + heralds (paired differences with CIs).
- Violation severity: the mean shortfall of the violating epochs, the rate among delivering epochs, and the per-pair rate.
- `run_confirm.py robust`: device mismatch in five variants (×0.5, ×1.5, hardware_like, hardware_frames, pair_corr_0.02). Settings are stress at F\* = 0.95 and realistic at 0.97, each with fast drift and jumps. Reported descriptively; failures are expected and will be reported as such.
- `run_confirm.py stack`: the full deployment stack. Components:
  - half-coherent link (κ = 0.5), compensated by tomography on 10% of the pairs;
  - device hardware_frames;
  - F\* = 0.95;
  - with and without local calibration.
- `run_regime_map.py`: the regime map over p ∈ {0.0075, 0.02, 0.045, 0.09} × F\* ∈ {0.94, …, 0.98}, with seeds 300–305.
  - Reported quantity: where ACED (or ACED-deploy) beats the best fixed DEJMPS schedule chosen in hindsight per cell, and where it does not.
- `run_narrowband.py`: the narrowband-memory case study, with seeds 400–411.

## 4. Reporting rules

- All runs are reported. No run, seed or scenario is dropped.
- Rates among delivering epochs are pooled as n_viol / n_deliv over runs. They are never averaged over runs, which would count runs that never deliver as zero.
- If a hypothesis fails, the paper says so in the abstract.

## 5. Code hashes (SHA-256) at freezing

```
1d6aeca7d56a95734e2b66bf57fcee234d4c9206bd122bd9c448da23342576cc aced/bell.py
50456a79cfe24cb9b1ad7b4b6cf59f75d641be5196d7b21d2c49fee89d084693 aced/compensation.py
b3f686fb685c409afe57a3bddcb29afc7c1cb60fcc0429ca794dc4ef09085154 aced/filter.py
0720e30bf61a0bee8547529b559322197ba8ef5b500c253b0d76390d214bf704 aced/link.py
794eb555137364d05019d544903b06e1584ec1a652f4d42e593d4c524536e9bc aced/planner.py
c11933dd9df073364d653d30ec9292530a18705562ed939f591729599e5493b1 aced/policies.py
d9905d658018f5d762a50a0cc3d28d17451492b727b95f10e190a8e5d6946236 aced/sim.py
4f7240a6a703f7e2eb0506aee74ebb814f52bf3e107bb3c872838a4f52606ece scripts/run_paper_benchmark.py
```

## 6. Amendments

**2026-09-24, before any confirmatory result was inspected.**
Section 2 originally described the bootstrap p-value of H1 as the fraction of recentred bootstrap means "at or above" the observed mean.
That is the wrong tail for the one-sided test of H0: mean ≥ 0.10.
It now reads "at or below". The test itself is unchanged.

**2026-09-24, after the first analysis of the regime map (deviation).**
Raw delivery (R = 0) was added to the fixed schedules that form the best-fixed-in-hindsight comparator of the regime map (`run_regime_map.py "Raw (R=0)"`).
It is a fixed policy with no parameters, and adding it can only make the comparator stronger.
The paper reports this deviation.

**Other deviations from the frozen analysis code as of this date: none** (later ones are listed below).
The analysis scripts (`run_confirm.py`, `run_regime_map.py`, `run_narrowband.py`, `make_rev4.py`) were written at freezing time but are not hashed above.
Their later edits concern only formatting, extra descriptive macros and the raw-delivery comparator above.

**2026-09-24, revision 5 (after review; all post hoc and reported as such in the paper, SM Sec. "Pre-registered study").**
1. DEJMPS R = 1 was listed among the confirmation policies but omitted from `run_confirm.py main`.
   It was run afterwards on the same seeds (`run_confirm_extra.py fixed`), together with raw delivery.
2. An exploratory depth rule over all frame sequences was added (`run_confirm_extra.py drtune,drall`).
   Its margin was tuned on development seeds 0–5 by the same selection rule as the frozen depth rule.
3. **Sensitivity analysis.** The scenario generators are seeded by the seed alone, so runs with equal seeds are correlated.
   H2 was therefore repeated with one unit per seed (12 units), with Holm correction over the eight tests.
   It holds in three of four cells; in the stress cell at F* = 0.97, Holm p = 0.055.
   H1 was also repeated with a seed-clustered bootstrap, and its conclusions do not change.
   The pre-registered tests are reported unchanged alongside this analysis.
4. Post hoc descriptive analyses:
   - a comparison with the best fixed schedule chosen in hindsight on the confirmation runs;
   - an equivalence test (±5 points of the oracle's goodput) between ACED and the tomography hybrid;
   - the composition of the certification sample (`run_confirm_extra.py certdiag`).
5. **Correction to the narrowband study.** Compensation is now applied before storage, all four scenarios are used, and link randomness is set per (scenario, seed).
   The earlier result is kept as `results/narrowband_v1_comp_after_storage.json`.
6. `scripts/tune_deploy.py` reproduces `results/deploy_tuning.json`.
   `MANIFEST.sha256` records hashes of all code and results at submission.
7. **Recommendation to the authors:** deposit this file and the manifest in a public timestamped archive (OSF or Zenodo).

**Revision 6.**
The document was renamed from "pre-registration" to "pre-specified analysis plan", because it was not publicly deposited before the runs.
Two frozen files were edited after freezing:
- `aced/policies.py`: the exploratory all-frames depth rule was added as a new branch; the frozen policies are unchanged.
- `scripts/run_paper_benchmark.py`: a pool initializer for spawn platforms and wording in comments.

Their frozen versions are in `paper/frozen_code/`, with matching hashes.

**Revision 7 (2026-09-24): measured-drift scenario (exploratory, added after the main study).**
The narrowband case was repeated with the measured polarization drift of a deployed 14.4-km urban fibre (Kucera et al., npj Quantum Inf. 10, 88 (2024); Zenodo 13369496, CC-BY 4.0), using `scripts/run_measured_drift.py`.
- Design, fixed before any controller run on these data:
  - epochs of 60 s with N = 64 pairs, T = 400 epochs per run;
  - runs are the 21 non-overlapping blocks of valid epochs (seeds 500–520 index the blocks);
  - compensation from reference light every epoch (K = 1) or every ten epochs (K = 10), or from tomography (as in the synthetic case);
  - all other parameters and the policies are those of `run_narrowband.py`.
- K = 10 was chosen after inspecting the drift statistics (residual infidelity against lag), not controller results.
- One window (seed 505, K = 10, F* = 0.95) was run once as a timing test before the full run; that run is part of the reported set.
- This study is exploratory. It is not covered by the confirmatory tests.
