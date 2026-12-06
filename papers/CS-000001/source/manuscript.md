# Natural-frequency misspecification and posterior interval coverage in a physics-informed oscillator model

AI-generated research manuscript; internally machine-reviewed; not human peer-reviewed.

## Abstract

Enforcing an inaccurate equation of motion can improve point predictions while concentrating uncertainty around an incorrect trajectory. We tested the prediction that an upward error in an oscillator’s assumed natural frequency would cause nominal 0.95 posterior intervals to undercover the noise-free trajectory. We compared a Gaussian-process baseline (M0), a physics-informed model (M1), and a model allowing a constant forcing discrepancy (M2). With fixed kernel hyperparameters, M0 already had empirical coverage of 0.979–0.996. Across three sample sizes, three frequency settings, and five physics weights, the largest absolute mean M1−M0 coverage difference was 0.0057. M1 coverage remained above nominal throughout. Paired bootstrap intervals supported lower negative log likelihood for M1 in every cell and lower root mean squared error at both larger sample sizes. M2 tracked M1 closely at all five physics weights. H1 was falsified under the preregistered criterion within this fixed-hyperparameter design. In an exploratory, post-hoc analysis, fitting the baseline hyperparameters brought coverage closer to 0.95 at every sample size. The experiment identifies a source of baseline conservatism while leaving its sensitivity to undercoverage undetermined.

## 1. Introduction

An oscillator’s natural frequency determines how a displacement observed at one time constrains motion at another. A physics-informed model uses this relationship when estimating a trajectory from noisy observations. If the assumed frequency is too high, stronger enforcement of the equation of motion could increase trajectory error while reducing posterior uncertainty. The combination would matter for inference if intervals around the fitted trajectory began to exclude the reference trajectory more often than their nominal level allows.

Physics-informed neural networks and Gaussian processes offer established approaches to incorporating differential equations into estimation [1, 2]. Their uncertainty estimates require evaluation alongside point accuracy and predictive density [3]. For example, a decrease in coverage can improve calibration when the baseline covers too often. Conversely, an improvement in predictive density can coexist with excess coverage at a particular nominal level.

H1 predicted that enforcing the oscillator dynamics would produce undercoverage when the assumed natural frequency was inaccurate. We compared each physics-informed fit with a baseline fit to the same observations. The correctly specified frequency supplied a reference for measuring how much predictive performance changed as the assumed frequency moved away from the generating value.

## 2. Experimental protocol

### 2.1 Reference trajectory, observations, and evaluation grid

The noise-free displacement \(y(t)\) satisfied

\[
y''(t)+2\zeta w_0 y'(t)+w_0^2y(t)=0,\qquad
y(0)=1,\qquad y'(0)=0,\qquad t\in[0,10].
\]

The reference natural frequency was \(w_0=1.0\), and the damping ratio was \(\zeta=0.10\). We computed the reference trajectory with `solve_ivp` using `DOP853`, relative tolerance `1e-10`, and absolute tolerance `1e-12`. For each \(N\in\{10,20,40\}\), the training times were uniformly spaced on \([0,10]\) and included both endpoints. Observations consisted of the reference displacement plus noise with standard deviation \(\sigma=0.05\).

Evaluation used 200 uniformly spaced times on \([0,10]\) (`linspace(0,10,200)`). The interior evaluation times did not coincide with training times; the two endpoints \(t=0\) and \(t=10\) were shared with the training grid for every \(N\). Since coverage is an average over 200 points, this endpoint overlap can change any seed's coverage by at most \(2/200=0.01\). At each evaluation time, the reference value was the noise-free numerical solution linearly interpolated from the 2001-point DOP853 reference grid. We evaluated posterior intervals for the latent displacement, using posterior variance without adding observation noise variance. This choice makes coverage interpretable as the frequency with which an interval contains the underlying trajectory.

### 2.2 Gaussian-process posterior and physics constraint

Let \(f\) denote the latent trajectory, \(T\) the vector of training times, and \(\mathbf d\) the observed displacements. Write \(m\) and \(k\) for the prior mean and covariance, and \(K_{UV}=k(U,V)\) for a covariance matrix or vector. The Gaussian process had a **zero prior mean** and a **Matérn-5/2 kernel**

\[
m(t)=0,\qquad k(s,t)=s_f^2\left(1+\sqrt5\,r+\frac{5r^2}{3}\right)e^{-\sqrt5\,r},\quad r=\frac{|s-t|}{\ell},
\]

with kernel variance and length scale fixed at \(s_f^2=1.0\) (`sf2`) and \(\ell=1.0\) (`ell`). Fixing them isolated the effect of changing the physics constraint and prevented marginal-likelihood fitting from absorbing frequency misspecification by changing the kernel. The Matérn-5/2 family was adopted because its sample paths are twice differentiable, so the second derivative \(L_a f\) required by the physics operator is well defined; both independent implementations used this kernel and the zero mean, as recorded in the locked protocol (`protocol.md`, SHA-256 prefix `5fabb792`). Writing \(\tau=s-t\) and \(z=\sqrt5\,|\tau|/\ell\), the derivative orders needed for the operator covariances are

\[
k'(\tau)=-\frac{5s_f^2}{3\ell^2}\tau(1+z)e^{-z},\qquad
k''(\tau)=-\frac{5s_f^2}{3\ell^2}(1+z-z^2)e^{-z},
\]
\[
k^{(4)}(\tau)=\frac{25s_f^2}{3\ell^4}\left(3-5z+z^2\right)e^{-z}.
\]

Covariances of derivatives follow from \(\operatorname{Cov}(f^{(m)}(s),f^{(n)}(t))=(-1)^n k^{(m+n)}(\tau)\). Both implementations used these closed forms (implementation A) or their equivalent analytic factorisation (implementation B), which agreed in the reconciliation.

M0 conditions only on the displacement observations. With \(A=K_{TT}+\sigma^2 I\), its posterior mean and covariance are

\[
m_0(t)=m(t)+K_{tT}A^{-1}\{\mathbf d-m(T)\},\qquad
C_0(s,t)=k(s,t)-K_{sT}A^{-1}K_{Tt}.
\]

The assumed frequency was \(w_a=w_0(1+\delta)\), with \(\delta\in\{0,0.10,0.25\}\). The damping ratio stayed fixed as \(w_a\) changed in both coefficients of the assumed operator,

\[
L_a f(t)=f''(t)+2\zeta w_a f'(t)+w_a^2 f(t).
\]

Let \(Q\) contain the \(M_c=50\) uniformly spaced collocation times on \([0,10]\), and let \(g=(L_a f)(Q)\) be the residual vector. Under the M0 posterior, define \(u=(L_a m_0)(Q)\), \(B(t)=\operatorname{Cov}_0(f(t),g)\), and \(R=\operatorname{Cov}_0(g,g)\). Applying \(L_a\) to the collocation argument of \(C_0\) gives \(B\). Applying it to both arguments at the collocation times gives \(R\).

M1 and M2 condition on residual pseudo-observations with target vector \(b\) and independent Gaussian noise of variance \(1/\lambda\). With \(S=R+\lambda^{-1}I\), the updated posterior is

\[
m_b(t)=m_0(t)+B(t)S^{-1}(b-u),\qquad
C_b(s,t)=C_0(s,t)-B(s)S^{-1}B(t)^\top.
\]

**Table 1. Models and residual targets.**

| Model | Definition |
|---|---|
| M0 | Displacement posterior with mean \(m_0\) and covariance \(C_0\), independent of \(w_a\) |
| M1 | Residual-conditioned posterior with \(b=0\), enforcing homogeneous dynamics |
| M2 | Residual-conditioned posterior with \(b=c\mathbf 1\), where \(c=\mathbf 1^\top u/M_c\) is the mean assumed-operator residual under M0 at the collocation times |

M2 uses \(c\) as a plug-in constant forcing offset. At a given weight, the two physics-informed models have the same covariance update. Their means can differ through the residual target. The physics weights were \(\lambda\in\{0.01,0.1,1,10,100\}\), with larger weights giving more precise residual pseudo-observations.

### 2.3 Hypothesis, outcomes, and paired uncertainty estimates

The stated hypothesis was “the prediction that enforcing the oscillator dynamics would produce undercoverage when the assumed natural frequency was inaccurate.” Its observable outcome was absolute empirical coverage below 0.95. A negative M1−M0 coverage difference alone can occur while both models remain above nominal. The preregistered falsification criterion was: if the physics-informed GP keeps coverage at or above 90% and NLL no worse than the baseline across all misspecification levels and all weights, then H1 is refuted (protocol.md, section 2, SHA-256 prefix 5fabb792). The decision below applies this rule as written, at the level of the 20-seed cell mean used in the protocol's statistical analysis (section 8); the 90% threshold is a decision threshold on mean coverage, distinct from the 0.95 nominal level of the individual posterior intervals. For completeness, the smallest single-seed coverage among M1 at \(\lambda=1\) was 0.885 (at \(N=20\)); cell means nevertheless exceeded 0.90 everywhere, so the preregistered mean-level criterion is met while individual seeds can fall below it.

For each seed, coverage was the fraction of evaluation times at which the nominal 0.95 posterior interval contained the reference displacement. Root mean squared error (RMSE) measured the error of the posterior mean, and negative log likelihood (NLL) evaluated the predictive density assigned to the reference values. Lower RMSE and NLL indicate better performance.

We report implementation A’s means over 20 seeds. Within each grid cell, we computed M1−M0 differences within seeds and resampled the 20 seed pairs together. Bootstrap 95% confidence intervals (CIs) used 1000 resamples with bootstrap seed 12345. These CIs quantify uncertainty in the mean paired difference. The posterior intervals used for coverage quantify uncertainty in displacement at individual evaluation times. We computed paired differences before rounding the model means.

## 3. Results

### 3.1 Absolute coverage and predictive performance

M0 covered the latent trajectory more frequently than the nominal 0.95 at every sample size (Table 2). Its coverage was highest at \(N=10\), where nearly every evaluation value fell within the interval. Baseline RMSE ranged from 0.0376 to 0.0468. This error scale and the baseline’s excess coverage provide the context for evaluating changes after imposing the physics constraint.

**Table 2. Baseline performance of M0, averaged over 20 seeds.**

| N | Coverage | RMSE | NLL |
|---|---|---|---|
| 10 | 0.996 | 0.0468 | -0.619 |
| 20 | 0.987 | 0.0456 | -1.489 |
| 40 | 0.979 | 0.0376 | -1.843 |

**Table 3. Implementation A model means over 20 seeds for every sample size and frequency offset.** Each entry gives coverage / RMSE / NLL. M0 is independent of \(\delta\). Table 4 gives the paired M1 results for all five weights.

| N | delta | M0 (cov/rmse/nll) | M1 λ=0.01 | M1 λ=1 | M1 λ=100 | M2 λ=1 | M2 λ=100 |
|---|---|---|---|---|---|---|---|
| 10 | 0.00 | 0.996 / 0.0468 / -0.619 | 0.995 / 0.0467 / -0.718 | 0.992 / 0.0465 / -1.221 | 0.991 / 0.0464 / -1.260 | 0.992 / 0.0465 / -1.221 | 0.991 / 0.0464 / -1.260 |
| 10 | 0.10 | 0.996 / 0.0468 / -0.619 | 0.995 / 0.0467 / -0.715 | 0.992 / 0.0465 / -1.211 | 0.991 / 0.0465 / -1.251 | 0.992 / 0.0465 / -1.211 | 0.991 / 0.0465 / -1.251 |
| 10 | 0.25 | 0.996 / 0.0468 / -0.619 | 0.995 / 0.0467 / -0.709 | 0.992 / 0.0470 / -1.194 | 0.992 / 0.0470 / -1.234 | 0.992 / 0.0470 / -1.194 | 0.991 / 0.0471 / -1.233 |
| 20 | 0.00 | 0.987 / 0.0456 / -1.489 | 0.986 / 0.0452 / -1.521 | 0.982 / 0.0415 / -1.697 | 0.982 / 0.0410 / -1.713 | 0.982 / 0.0415 / -1.697 | 0.982 / 0.0410 / -1.713 |
| 20 | 0.10 | 0.987 / 0.0456 / -1.489 | 0.986 / 0.0452 / -1.520 | 0.982 / 0.0416 / -1.695 | 0.981 / 0.0411 / -1.711 | 0.982 / 0.0416 / -1.695 | 0.981 / 0.0411 / -1.711 |
| 20 | 0.25 | 0.987 / 0.0456 / -1.489 | 0.986 / 0.0452 / -1.520 | 0.982 / 0.0417 / -1.692 | 0.982 / 0.0413 / -1.708 | 0.982 / 0.0417 / -1.692 | 0.982 / 0.0413 / -1.707 |
| 40 | 0.00 | 0.979 / 0.0376 / -1.843 | 0.980 / 0.0370 / -1.857 | 0.980 / 0.0328 / -1.976 | 0.979 / 0.0323 / -1.990 | 0.980 / 0.0328 / -1.976 | 0.979 / 0.0323 / -1.990 |
| 40 | 0.10 | 0.979 / 0.0376 / -1.843 | 0.980 / 0.0370 / -1.857 | 0.980 / 0.0328 / -1.975 | 0.980 / 0.0324 / -1.989 | 0.980 / 0.0328 / -1.975 | 0.980 / 0.0324 / -1.988 |
| 40 | 0.25 | 0.979 / 0.0376 / -1.843 | 0.980 / 0.0370 / -1.857 | 0.980 / 0.0329 / -1.973 | 0.980 / 0.0325 / -1.986 | 0.980 / 0.0329 / -1.973 | 0.980 / 0.0325 / -1.986 |

At \(N=10\) and \(\lambda=100\), increasing \(\delta\) from 0.00 to 0.25 raised M1’s RMSE from 0.0464 to 0.0470, slightly above M0’s 0.0468. Coverage remained close to 0.99. At \(N=40\) and the same weight, RMSE rose from 0.0323 to 0.0325 and remained below M0’s 0.0376. Thus the mean RMSE rose with frequency error at this weight, while the paired RMSE intervals at N=10 still included zero (see Table 4); the constrained fit retained a predictive-density advantage over baseline throughout.

For readability, Table 3 reports M1 at three representative weights and M2 at two; the complete seed-averaged results for all five weights of both models are in `reconcile/full_summary.json`. Across every cell and all five weights, M2 tracked M1 closely: the largest absolute differences were 0.0005 in coverage, \(5\times10^{-5}\) in RMSE, and \(3\times10^{-4}\) in NLL. The discrepancy correction therefore had a negligible effect at the reported precision. This is consistent with the discrepancy offset \(c\) being close to zero under the zero-mean prior and fixed hyperparameters, so that M2 effectively reduced to M1 in this experiment; the comparison does not rule out a larger discrepancy effect under other priors or hyperparameters.

### 3.2 Paired comparisons across all weights

**Table 4. Paired M1−M0 differences with bootstrap 95% CIs.** Each entry gives the mean difference [lower bound, upper bound] across 20 seeds, using 1000 bootstrap resamples and seed 12345.

| N | delta | λ | Δcoverage mean [CI] | ΔNLL mean [CI] | ΔRMSE mean [CI] |
|---|---|---|---|---|---|
| 10 | 0.00 | 0.01 | -0.0005 [-0.0013, 0.0000] | -0.0992 [-0.1012, -0.0973] | -0.0001 [-0.0003, 0.0001] |
| 10 | 0.00 | 0.1 | -0.0020 [-0.0038, -0.0005] | -0.3981 [-0.4081, -0.3880] | -0.0002 [-0.0008, 0.0005] |
| 10 | 0.00 | 1.0 | -0.0040 [-0.0073, -0.0013] | -0.6014 [-0.6201, -0.5825] | -0.0003 [-0.0011, 0.0005] |
| 10 | 0.00 | 10.0 | -0.0045 [-0.0078, -0.0015] | -0.6369 [-0.6574, -0.6159] | -0.0003 [-0.0012, 0.0005] |
| 10 | 0.00 | 100.0 | -0.0045 [-0.0078, -0.0015] | -0.6407 [-0.6615, -0.6196] | -0.0003 [-0.0012, 0.0005] |
| 10 | 0.10 | 0.01 | -0.0005 [-0.0013, 0.0000] | -0.0958 [-0.0977, -0.0940] | -0.0001 [-0.0004, 0.0001] |
| 10 | 0.10 | 0.1 | -0.0020 [-0.0038, -0.0005] | -0.3894 [-0.3992, -0.3796] | -0.0002 [-0.0009, 0.0006] |
| 10 | 0.10 | 1.0 | -0.0040 [-0.0073, -0.0013] | -0.5922 [-0.6105, -0.5735] | -0.0003 [-0.0013, 0.0008] |
| 10 | 0.10 | 10.0 | -0.0048 [-0.0085, -0.0015] | -0.6277 [-0.6479, -0.6072] | -0.0003 [-0.0013, 0.0008] |
| 10 | 0.10 | 100.0 | -0.0048 [-0.0085, -0.0015] | -0.6316 [-0.6520, -0.6108] | -0.0003 [-0.0014, 0.0008] |
| 10 | 0.25 | 0.01 | -0.0005 [-0.0013, 0.0000] | -0.0903 [-0.0921, -0.0885] | -0.0001 [-0.0004, 0.0002] |
| 10 | 0.25 | 0.1 | -0.0020 [-0.0038, -0.0005] | -0.3744 [-0.3838, -0.3650] | 0.0000 [-0.0010, 0.0011] |
| 10 | 0.25 | 1.0 | -0.0040 [-0.0075, -0.0010] | -0.5753 [-0.5929, -0.5576] | 0.0002 [-0.0012, 0.0016] |
| 10 | 0.25 | 10.0 | -0.0040 [-0.0073, -0.0013] | -0.6108 [-0.6302, -0.5912] | 0.0002 [-0.0012, 0.0017] |
| 10 | 0.25 | 100.0 | -0.0040 [-0.0073, -0.0013] | -0.6146 [-0.6342, -0.5949] | 0.0002 [-0.0012, 0.0017] |
| 20 | 0.00 | 0.01 | -0.0013 [-0.0023, -0.0003] | -0.0319 [-0.0341, -0.0299] | -0.0004 [-0.0005, -0.0003] |
| 20 | 0.00 | 0.1 | -0.0033 [-0.0063, -0.0005] | -0.1334 [-0.1430, -0.1235] | -0.0022 [-0.0025, -0.0018] |
| 20 | 0.00 | 1.0 | -0.0055 [-0.0120, -0.0003] | -0.2088 [-0.2252, -0.1925] | -0.0041 [-0.0048, -0.0034] |
| 20 | 0.00 | 10.0 | -0.0055 [-0.0125, 0.0003] | -0.2231 [-0.2409, -0.2056] | -0.0045 [-0.0053, -0.0037] |
| 20 | 0.00 | 100.0 | -0.0055 [-0.0125, 0.0003] | -0.2246 [-0.2427, -0.2070] | -0.0046 [-0.0054, -0.0038] |
| 20 | 0.10 | 0.01 | -0.0013 [-0.0023, -0.0003] | -0.0316 [-0.0337, -0.0295] | -0.0004 [-0.0005, -0.0003] |
| 20 | 0.10 | 0.1 | -0.0033 [-0.0063, -0.0005] | -0.1321 [-0.1418, -0.1223] | -0.0021 [-0.0025, -0.0017] |
| 20 | 0.10 | 1.0 | -0.0055 [-0.0120, -0.0003] | -0.2069 [-0.2231, -0.1906] | -0.0040 [-0.0047, -0.0033] |
| 20 | 0.10 | 10.0 | -0.0057 [-0.0127, -0.0003] | -0.2210 [-0.2386, -0.2034] | -0.0044 [-0.0052, -0.0036] |
| 20 | 0.10 | 100.0 | -0.0057 [-0.0127, -0.0003] | -0.2226 [-0.2403, -0.2048] | -0.0045 [-0.0053, -0.0037] |
| 20 | 0.25 | 0.01 | -0.0010 [-0.0020, -0.0003] | -0.0310 [-0.0330, -0.0289] | -0.0004 [-0.0004, -0.0003] |
| 20 | 0.25 | 0.1 | -0.0030 [-0.0060, -0.0003] | -0.1300 [-0.1398, -0.1200] | -0.0020 [-0.0024, -0.0016] |
| 20 | 0.25 | 1.0 | -0.0052 [-0.0118, -0.0002] | -0.2036 [-0.2197, -0.1873] | -0.0039 [-0.0046, -0.0031] |
| 20 | 0.25 | 10.0 | -0.0055 [-0.0125, -0.0003] | -0.2174 [-0.2348, -0.1997] | -0.0043 [-0.0051, -0.0035] |
| 20 | 0.25 | 100.0 | -0.0055 [-0.0125, -0.0003] | -0.2190 [-0.2365, -0.2011] | -0.0043 [-0.0051, -0.0035] |
| 40 | 0.00 | 0.01 | 0.0005 [-0.0005, 0.0015] | -0.0142 [-0.0151, -0.0132] | -0.0005 [-0.0006, -0.0005] |
| 40 | 0.00 | 0.1 | 0.0005 [-0.0033, 0.0037] | -0.0743 [-0.0792, -0.0692] | -0.0028 [-0.0031, -0.0025] |
| 40 | 0.00 | 1.0 | 0.0010 [-0.0045, 0.0055] | -0.1334 [-0.1421, -0.1244] | -0.0048 [-0.0053, -0.0043] |
| 40 | 0.00 | 10.0 | 0.0005 [-0.0052, 0.0045] | -0.1457 [-0.1552, -0.1359] | -0.0052 [-0.0057, -0.0047] |
| 40 | 0.00 | 100.0 | -0.0000 [-0.0055, 0.0037] | -0.1470 [-0.1567, -0.1371] | -0.0052 [-0.0058, -0.0047] |
| 40 | 0.10 | 0.01 | 0.0005 [-0.0005, 0.0015] | -0.0141 [-0.0150, -0.0131] | -0.0005 [-0.0006, -0.0005] |
| 40 | 0.10 | 0.1 | 0.0005 [-0.0033, 0.0037] | -0.0736 [-0.0784, -0.0685] | -0.0027 [-0.0030, -0.0024] |
| 40 | 0.10 | 1.0 | 0.0012 [-0.0038, 0.0055] | -0.1322 [-0.1410, -0.1234] | -0.0048 [-0.0052, -0.0042] |
| 40 | 0.10 | 10.0 | 0.0007 [-0.0052, 0.0052] | -0.1444 [-0.1540, -0.1347] | -0.0052 [-0.0057, -0.0046] |
| 40 | 0.10 | 100.0 | 0.0007 [-0.0052, 0.0052] | -0.1458 [-0.1555, -0.1359] | -0.0052 [-0.0057, -0.0046] |
| 40 | 0.25 | 0.01 | 0.0005 [-0.0005, 0.0015] | -0.0138 [-0.0147, -0.0129] | -0.0005 [-0.0006, -0.0005] |
| 40 | 0.25 | 0.1 | 0.0002 [-0.0038, 0.0037] | -0.0724 [-0.0771, -0.0673] | -0.0027 [-0.0030, -0.0024] |
| 40 | 0.25 | 1.0 | 0.0012 [-0.0038, 0.0057] | -0.1301 [-0.1388, -0.1213] | -0.0047 [-0.0052, -0.0042] |
| 40 | 0.25 | 10.0 | 0.0010 [-0.0052, 0.0057] | -0.1421 [-0.1518, -0.1324] | -0.0051 [-0.0056, -0.0045] |
| 40 | 0.25 | 100.0 | 0.0010 [-0.0052, 0.0057] | -0.1435 [-0.1532, -0.1336] | -0.0051 [-0.0056, -0.0045] |

All mean coverage differences were negative at \(N=10\) and \(N=20\). The largest absolute difference, 0.0057, occurred at \(N=20,\delta=0.10\) for both \(\lambda=10\) and \(\lambda=100\). Both CIs lay below zero. Even at \(\lambda=100\), however, M1 coverage was 0.981 against a baseline of 0.987. At \(N=40\), every coverage-difference CI included zero.

Every paired NLL interval lay below zero. At each fixed sample size and weight, the NLL gain diminished as the frequency offset increased. For RMSE, every paired interval included zero at \(N=10\), including settings with large NLL gains. Every RMSE interval lay below zero at \(N=20\) and \(N=40\). Raising the weight from 10 to 100 produced little further change in mean point error.

### 3.3 Numerical boundary validation

For \(N=40,\delta=0.1\), seed 6, M2, and \(\lambda=10\), implementation A gave coverage of 0.985 and implementation B gave 0.99. Their RMSE values differed by \(4.4\times10^{-8}\). A floating-point perturbation changed interval membership for a reference value at the boundary. Counting that value differently changed the coverage fraction, while the continuous error measure agreed closely. Both implementations gave coverage above 0.95 in this case.

### 3.4 EXPLORATORY / post-hoc sensitivity to baseline hyperparameters

We examined whether the fixed kernel settings contributed to excess coverage before imposing a physics constraint. This analysis was outside the preregistration and involved M0 alone. We compared the fixed settings with type-II maximum-likelihood (ML-II) estimates obtained by fitting the kernel hyperparameters through the marginal likelihood.

**Table 5. Exploratory baseline sensitivity, averaged over 20 seeds.** The fitted columns give the mean hyperparameters across fits.

| N | Fixed M0 coverage | ML-II M0 coverage | Fitted \(s_f^2\) | Fitted \(\ell\) |
|---|---|---|---|---|
| 10 | 0.9958 | 0.9738 | 0.5132 | 2.4568 |
| 20 | 0.9872 | 0.9782 | 0.5662 | 2.7042 |
| 40 | 0.9790 | 0.9573 | 0.6446 | 2.9463 |

At every sample size, ML-II fitted a smaller mean kernel variance and a longer mean length scale than the fixed values. Coverage moved toward 0.95 in each comparison, reaching 0.9573 at \(N=40\). This response supports the diagnosis that the fixed, uncalibrated kernel settings contributed to baseline overcoverage. Both hyperparameters varied together, so the comparison cannot isolate their individual contributions. The source is `results/exploratory_summary.json`, with reported SHA-256 prefix `1b5247835f38cf6d`.

## 4. Discussion

Frequency misspecification affected predictive performance even though H1’s coverage prediction failed. The clearest example was the smallest sample at the largest physics weight. Increasing the frequency offset reduced the NLL advantage and moved mean RMSE above the baseline value. The paired RMSE interval still included zero, and coverage remained close to 0.99. At the larger sample sizes, the constrained model retained gains in both predictive density and point accuracy throughout the tested grid.

The baseline limits what this experiment establishes about undercoverage. M0 began at 0.979–0.996, and the largest absolute mean coverage change after adding physics was 0.0057. The experiment resolved some small decreases relative to M0, yet each decrease started from a conservative baseline. Its ability to detect undercoverage remains unestablished. The exploratory comparison shows that the coverage measure responded to hyperparameter fitting, although even the fitted baseline means remained above 0.95. It supplies no test of how M1 would behave with fitted hyperparameters.

Coverage at one nominal level measures how often the realized trajectory falls within the reported bounds. Excess coverage is consistent with posterior uncertainty that is large relative to the realized errors. It cannot, by itself, separate the contribution of interval width from that of posterior mean accuracy. The evidence linking conservatism to hyperparameter choice comes from the change in M0 coverage when those settings were fitted. That finding concerns this oscillator and these kernel settings and gives no basis for attributing excess dispersion to physics-informed models generally.

## 5. Conclusion

H1 was falsified under the preregistered criterion for the tested oscillator with \(s_f^2=1.0\), \(\ell=1.0\), \(w_0=1.0\), \(\zeta=0.10\), \(\sigma=0.05\), \(N\in\{10,20,40\}\), and \(\delta\in\{0,0.10,0.25\}\). Across the five tested weights, M1’s seed-averaged coverage exceeded 0.95. The upward frequency offsets weakened the predictive benefit of the physics constraint, while the coverage changes remained small relative to the baseline’s excess coverage. Post-hoc baseline fitting brought coverage closer to nominal and helps explain the starting point of the preregistered comparison. Sensitivity to undercoverage under other hyperparameter settings or oscillator conditions remains undetermined.

## AI use disclosure

GPT served as the lead manuscript author and produced implementation A. Claude produced implementation B and reviewed the manuscript. Gemini reviewed the manuscript. An execution AI orchestrated the workflow.

## References

1. Raissi M., Perdikaris P., Karniadakis G.E. (2019). Physics-informed neural networks. *J. Comput. Phys.* **378**, 686–707.
2. Chen Y., Hosseini B., Owhadi H., Stuart A.M. (2021). Solving and learning nonlinear PDEs with Gaussian processes. *J. Comput. Phys.* **447**, 110668.
3. Psaros A.F., Meng X., Zou Z., Guo L., Karniadakis G.E. (2023). Uncertainty quantification in scientific machine learning: Methods, metrics, and comparisons. *J. Comput. Phys.* **477**, 111902.