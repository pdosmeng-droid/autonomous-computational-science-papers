# LOCKED RESEARCH PROTOCOL — CS-C04

**Title:** Calibration of Physics-Informed Gaussian Processes under Data Scarcity and Physics Misspecification
**Project ID:** CS-C04
**Protocol version:** 1.0 (locked)
**Research direction:** Computer-Aided Science / Scientific ML

This protocol is frozen before any implementation. Both independent implementers (GPT = implementation A, Claude = implementation B) must follow it exactly. Deviations must be logged as blockers, not silently applied.

## 1. Research question
Under low-data regimes (N=10..40) on a damped harmonic oscillator, how does physics-residual weighting in a Gaussian-process surrogate affect (a) prediction RMSE and (b) uncertainty calibration (95% empirical coverage, NLL), especially when the assumed physical operator is misspecified?

## 2. Falsifiable hypothesis (H1)
- Exact physics: moderate physics weight reduces RMSE and improves 95% coverage vs. an unconstrained GP baseline.
- Misspecified physics (>=10% error in assumed damping): increasing physics weight degrades calibration (coverage falls below 80%, NLL rises), even when RMSE looks stable/improved — i.e. overconfidence.
- **Falsification criterion:** if physics-informed GP keeps coverage >= 90% AND NLL no worse than baseline across ALL misspecification levels and all weights, H1 is refuted.

## 3. Ground-truth system (synthetic, deterministic)
Damped harmonic oscillator: y'' + 2*zeta*w0*y' + w0^2*y = 0, y(0)=1, y'(0)=0.
- w0 = 1.0, zeta = 0.10. Integrate y(t) on t in [0,10] with scipy.integrate.solve_ivp (DOP853, rtol=1e-10, atol=1e-12) on a fine grid (2001 points); this is the reference solution via interpolation.
- Observations: take N points at uniformly spaced times in [0,10] (endpoints included), add i.i.d. Gaussian noise eps ~ N(0, sigma^2), sigma = 0.05.

## 4. Model family (all closed-form, NumPy/SciPy only, no optimizer)
Gaussian process regression with Matérn-5/2 kernel k(t,t') = sf2*(1 + sqrt5*r + 5*r^2/3)*exp(-sqrt5*r), r = |t-t'|/ell.
- Fixed hyperparameters: sf2 = 1.0, ell = 1.0, noise variance sigma2 = 0.05^2. NO marginal-likelihood re-optimization (avoids absorbing misspecification into noise — a documented confound).
- Three methods:
  - **M0 baseline:** standard GP conditioned only on the N noisy observations.
  - **M1 physics-GP:** augment with physics-residual pseudo-observations at M_c = 50 collocation points uniformly in [0,10]. Assumed operator L_a y = y'' + 2*zeta_a*w_a*y' + w_a^2*y. Here w_a = w0*(1+delta). Residual observations r = L_a y ~ N(0, sigma_phys^2), sigma_phys^2 = 1/lambda_phys. Use the linear-operator GP covariance identities: cov(L y(s), y(t)) = L_s k(s,t); cov(L y(s), L y(s')) = L_s L_s' k(s,s'). Derivatives w.r.t. s (analytic or high-accuracy finite difference with h=1e-4; both must agree to 1e-4). Physics weight lambda_phys fixed per run.
  - **M2 discrepancy-GP:** same as M1 but add a smooth discrepancy term: allow the assumed operator to include an extra learned constant forcing offset c fitted by residual-mean matching (c = mean of L_a y on collocation under baseline posterior); this represents a misspecification-aware correction. Keep lambda_phys equal to M1's current value.
- Physics weighting lambda_phys schedule: {0.01, 0.1, 1, 10, 100}. (lambda=0.01 ~ negligible physics.)

## 5. Misspecification levels
delta (relative error in assumed natural frequency/operator): {0.00, 0.10, 0.25}. zeta_a = zeta (damping held correct); only w_a is perturbed. This isolates a single, interpretable misspecification axis.

## 6. Data regime & seeds
- N in {10, 20, 40}.
- Seeds: 0..19 (20 independent noise draws per cell). Full factorial: 3 N x 3 delta x 20 seeds = 180 cells; each cell evaluates M0, M1 at 5 lambdas, M2 at 5 lambdas.

## 7. Metrics (on 200 uniformly spaced test points in [0,10])
- RMSE = sqrt(mean((mu_test - y_true)^2)).
- 95% empirical coverage = fraction of test points with |mu - y_true| <= 1.96*sqrt(var_test).
- NLL = mean(0.5*log(2*pi*var) + (y_true-mu)^2/(2*var)).

## 8. Statistical analysis (pre-registered)
- For each (N, delta): compute paired per-seed Delta_coverage = coverage(M1 best-lambda) - coverage(M0), and Delta_NLL, Delta_RMSE.
- Report mean and 95% CI via bootstrap over 20 seeds (1000 resamples, seed 12345).
- "Calibration collapse" declared if mean Delta_coverage < -0.05 with CI excluding 0.
- Under-exploration flag if coverage(M1) < 0.80 at delta>=0.10.

## 9. Reproducibility tolerances
- Implementations A and B must agree on all metrics within 1e-4 absolute (same seeds, same protocol). Log max abs discrepancy per metric.
- All random draws use numpy default_rng(seed).
- Environment: Python 3.11, numpy, scipy. No GPU, no external data, no network at run time.

## 10. Termination / deliverables
- Minimum: CSV of all per-cell metrics for both implementations; reconciliation report with max discrepancies; calibration-vs-misspecification tables; reproducible scripts.
- No claim beyond what the evidence supports. Negative results are publishable.

## 11. Integrity constraints
- Do NOT tune on the test set. All comparisons pre-registered above.
- Do NOT fabricate numbers. All results must come from executed code with logged outputs and file hashes.
- Literature citations must be real; mark "source to be verified" if unverifiable offline.

Protocol hash (sha256 of this file's canonical content) is recorded in protocol.sha256.
