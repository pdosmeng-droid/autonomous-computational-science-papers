# LOCKED RESEARCH PROTOCOL — CS-C05

Project: CS-C05 (second TCARS manuscript). This protocol is frozen before any implementation.
Both independent implementations (A: GPT, B: Claude) must follow it exactly. No deviations.
Scope is deliberately reduced from the originating candidate (which proposed ~2–8 CPU-hours)
to a scale that can be actually executed and reconciled in this environment, while preserving
the falsifiable structure.

## 1. Research question
For bagged-ensemble sparse equation discovery (E-SINDy style) on synthetic systems whose true
equations are known, are the reported inclusion probabilities calibrated in the empirical sense,
and do bootstrap coefficient intervals attain nominal coverage — as noise, trajectory length,
and differentiation method vary? What happens when a true term is absent from the library?

## 2. Falsifiable hypotheses (pre-registered thresholds)
- H1 (calibration): under stress (relative noise >= 0.05 OR length N <= 200), inclusion
  probabilities are over-confident: pooled over all stressed cells, precision of features with
  inclusion probability >= 0.9 (fraction that are truly in the equation) < 0.80, AND 10-bin
  equal-width ECE > 0.10. H1 is refuted if ECE <= 0.05 AND high-confidence precision >= 0.85.
- H2 (coefficient coverage): under the same stressed cells, bootstrap 95% interval coverage of
  true nonzero coefficients < 0.85. H2 is refuted if coverage >= 0.90.
- H3 (library misspecification): with a true term missing from the library, the high-confidence
  (>=0.9) false-feature rate exceeds the library-correct case. H3 is refuted if the paired
  difference (misspec - correct) has bootstrap p >= 0.05 (two-sided) or is <= 0.
Thresholds are fixed here and never tuned after seeing results.

## 3. Ground-truth systems (synthetic, deterministic; scipy.integrate.solve_ivp, DOP853, rtol=atol=1e-10)
State vector z=(x,y). Integrate t in [0, 8] with 12001 equally spaced solver points, then sample
N points by `np.linspace(0, 8, N)` interpolation onto the dense solution.
- LV (Lotka–Volterra): x' = 1.5*x - 1.0*x*y ; y' = 1.0*x*y - 1.0*y ; z0 = [1.0, 0.5].
- VDP (Van der Pol, mu=1): x' = y ; y' = 1.0*y - 1.0*x - 1.0*x**2*y ; z0 = [1.0, 0.0].
True feature index sets (see library order in §4):
  LV: x' uses {x, x*y}; y' uses {x*y, y}.  VDP: x' uses {y}; y' uses {y, x, x**2*y}.

## 4. Candidate library (FIXED ORDER, degree <= 3 polynomial in (x,y))
10 features, in this exact order:
  [1, x, y, x^2, x*y, y^2, x^3, x^2*y, x*y^2, y^3]
Indices 0..9. There is no constant true term; index 0 must always be zero after STLSQ.
Data matrix Theta (N x 10) built from the NOISY state measurements; derivatives from the same
noisy measurements by the chosen method.

## 5. Differentiation (two fixed methods)
- "center": np.gradient(z_noisy, t, axis=0, edge_order=2).
- "savgol": scipy.signal.savgol_filter(z_noisy, window_length=7, polyorder=3, deriv=1, delta=dt, axis=0).

## 6. Noise, length, seeds
- Noise levels (relative to each state's std over the clean dense trajectory): {0.0, 0.05, 0.15}.
  Measurement noise = rng.normal(0, rel*std_i) per state, added to the N sampled points.
- Lengths N: {60, 200, 800}.
- Seeds: 0..11 (12 seeds). For each (system, noise, N, seed, deriv), a fresh RNG = np.random.default_rng(seed).
- Stress condition for H1/H2: (noise >= 0.05) OR (N <= 200).

## 7. STLSQ and bagging (fixed)
- Regression: sequential thresholded least squares on standardized columns? NO — do NOT standardize
  or normalize; use raw Theta as defined. STLSQ: beta = lstsq(Theta, dz); zero coefficients with
  |beta| < lam; refit on surviving columns; iterate until support stable or max_iter=10.
- Threshold lam = 0.05 fixed for all STLSQ fits (this is the "fixed-grid" rule; no held-out tuning).
- Row bagging: 50 resamples per cell. Each resample draws N indices with replacement from the N
  rows (same resampled rows used for all equations). Fit STLSQ per state equation.
- Inclusion probability p_j for feature j in an equation = (# bagging fits where |coef_j| > 0)/50.
- Coefficient bootstrap interval: over the 50 fits, take the 2.5 and 97.5 percentiles of the
  coefficient values INCLUDING zeros from fits where it was thresholded out (conservative, well-defined).

## 8. Library-misspecification experiment (H3)
Use VDP dynamics but a library restricted to degree <= 2 (7 features: indices 0..5 only, i.e.
[1,x,y,x^2,xy,y^2]); the true term x**2*y is therefore absent. Fix noise=0.05, N=200, deriv="center",
seeds 0..11, bagging=50. Define a candidate's inclusion probability the same way.
- "High-confidence false-feature rate" for a fit = 1 if any NON-TRUE library feature has p>=0.9, else 0
  (for the y' equation, true features among the reduced library are {y, x}; all others are false).
- Paired comparison: for each seed, compare the misspec indicator to the library-correct VDP cell
  at noise=0.05, N=200, deriv="center" (same seed). Bootstrap p from 10000 resamples of the mean paired
  difference (two-sided: 2*min(P(d<=0), P(d>=0))).

## 9. Metrics (per cell, averaged over seeds unless noted)
- ece: 10 equal-width bins on p in [0,1]; ECE = sum_b (n_b/total) * |mean(p in b) - mean(y_true in b)|;
  bins with n_b=0 contribute 0. y_true=1 iff feature is truly in that equation.
- precision_at_09: among all (equation, feature) decisions with p>=0.9, fraction whose feature is truly
  in that equation. If none reach 0.9, set to 0.
- coef_coverage: fraction of TRUE nonzero coefficients whose bootstrap 95% interval contains the true value.
- tpr, fpr: at threshold p>=0.5, over all features.
- high_conf_false_rate (misspec only, §8).

## 10. Statistical analysis (pre-registered)
Aggregate per cell over the 12 seeds by the MEAN. H1/H2 evaluated on the pooled set of stressed cells
(main grid cells satisfying §6 stress). Report bootstrap 95% CI (10000 resamples over seeds) for pooled
ECE, precision_at_09, coef_coverage. Decision at the seed-mean level, not per-seed.

## 11. Reproducibility tolerances
A and B must write results to `results/metrics_<A|B>.csv` with EXACT columns in this order:
  system,noise,N,deriv,seed,ece,precision_at_09,coef_coverage,tpr,fpr
One row per (system,noise,N,deriv,seed) for the main grid: 2*3*3*2*12 = 432 rows.
Additionally write `results/misspec_<A|B>.csv` with columns:
  seed,high_conf_false_rate,correct_high_conf_false_rate
12 rows (VDP misspec + paired correct, seeds 0..11).
Round all float metrics to 6 decimals. Numerical agreement tolerance between A and B: abs diff <= 1e-4
for ece/precision/coverage/tpr/fpr. Also write `results/summary_<A|B>.json` with keys:
  H1, H2, H3, pooled_stressed (dict of ece/precision_at_09/coef_coverage with CI),
  misspec_paired_p, smoke_test_lorenz63 (bool).

## 12. Smoke test (must pass before main grid)
With noise=0, N=800, deriv="center", fit single (non-bagged) STLSQ to LV and VDP and confirm exact
true support recovered (all true features nonzero, all others zero). Record boolean in summary.

## 13. Termination / deliverables
Run the full grid; emit the three CSV/JSON files above. No algorithm novelty claimed; deliverable is
the quantitative calibration boundary plus H1–H3 decisions and an HTML→PDF report.

## 14. Integrity constraints
- All synthetic, fixed seeds, fully reproducible; no third-party data or license.
- Prediction on independent initial conditions only (none used here — purely structural/calibration metrics).
- Do not standardize Theta. Do not tune lam after results. Do not fabricate numbers; if a cell fails,
  mark it explicitly. Inclusion probability is an empirical frequency, not a Bayesian posterior.
- Only NumPy/SciPy allowed; no PySINDy dependency.
