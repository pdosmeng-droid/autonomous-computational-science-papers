import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter


OUT = Path("results")
SEEDS = range(12)
METRICS = ("ece", "precision_at_09", "coef_coverage", "tpr", "fpr")
DENSE_T = np.linspace(0.0, 8.0, 12001)
TRUTH = {system: np.zeros((10, 2)) for system in ("LV", "VDP")}
TRUTH["LV"][[1, 4], 0] = [1.5, -1.0]
TRUTH["LV"][[2, 4], 1] = [-1.0, 1.0]
TRUTH["VDP"][2, 0] = 1.0
TRUTH["VDP"][[1, 2, 7], 1] = [-1.0, 1.0, -1.0]


def trajectory(system):
    def rhs(t, z):
        x, y = z
        if system == "LV":
            return 1.5 * x - x * y, x * y - y
        return y, y - x - x**2 * y

    initial = [1.0, 0.5] if system == "LV" else [1.0, 0.0]
    sol = solve_ivp(rhs, (0.0, 8.0), initial, t_eval=DENSE_T,
                    method="DOP853", rtol=1e-10, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"{system}: {sol.message}")
    return sol.y.T


def sample(dense, n):
    t = np.linspace(0.0, 8.0, n)
    clean = np.column_stack([np.interp(t, DENSE_T, state) for state in dense.T])
    return t, clean


def observations(t, clean, scale, noise, deriv, seed):
    rng = np.random.default_rng(seed)
    z = clean + rng.normal(0.0, noise * scale, size=clean.shape)
    x, y = z.T
    theta = np.column_stack((np.ones_like(x), x, y, x**2, x*y, y**2,
                             x**3, x**2*y, x*y**2, y**3))
    if deriv == "center":
        dz = np.gradient(z, t, axis=0, edge_order=2)
    else:
        dz = savgol_filter(z, 7, 3, deriv=1, delta=t[1] - t[0], axis=0)
    return theta, dz, rng


def stlsq(theta, dz):
    beta = np.linalg.lstsq(theta, dz, rcond=None)[0]
    for eq in range(dz.shape[1]):
        coef = beta[:, eq]
        previous = np.ones(len(coef), dtype=bool)
        for _ in range(10):
            active = np.abs(coef) >= 0.05
            active[0] = False
            if np.array_equal(active, previous):
                break
            coef.fill(0.0)
            if not active.any():
                break
            coef[active] = np.linalg.lstsq(theta[:, active], dz[:, eq], rcond=None)[0]
            previous = active
    if not np.isfinite(beta).all():
        raise FloatingPointError("Nonfinite STLSQ coefficient")
    return beta


def smoke_test(trajectories):
    for system, dense in trajectories.items():
        t, clean = sample(dense, 800)
        theta, dz, _ = observations(t, clean, dense.std(axis=0), 0.0, "center", 0)
        if not np.array_equal(stlsq(theta, dz) != 0, TRUTH[system] != 0):
            return False
    return True


def bag(theta, dz, rows):
    return np.stack([stlsq(theta[idx], dz[idx]) for idx in rows])


def metrics(fits, p, truth):
    present = truth != 0
    bins = np.minimum((p * 10).astype(int), 9)
    residual = np.bincount(bins.ravel(), weights=(p - present).ravel(), minlength=10)
    ece = np.abs(residual).sum() / p.size
    high = p >= 0.9
    precision = present[high].mean() if high.any() else 0.0
    low, upper = np.percentile(fits, [2.5, 97.5], axis=0)
    covered = (low <= truth) & (truth <= upper)
    selected = p >= 0.5
    return ece, precision, covered[present].mean(), selected[present].mean(), selected[~present].mean()


def false_indicator(p):
    # H3 pairs the VDP y' equation, whose cubic term is omitted.
    false_terms = TRUTH["VDP"][:len(p), 1] == 0
    return int(np.any(p[false_terms, 1] >= 0.9))


def run_grid(trajectories):
    stressed = [[] for _ in SEEDS]
    paired = np.full((len(SEEDS), 2), np.nan)
    with (OUT / "metrics_A.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("system", "noise", "N", "deriv", "seed", *METRICS))
        for system, dense in trajectories.items():
            scale = dense.std(axis=0)
            for noise in (0.0, 0.05, 0.15):
                for n in (60, 200, 800):
                    t, clean = sample(dense, n)
                    for deriv in ("center", "savgol"):
                        compare = (system, noise, n, deriv) == ("VDP", 0.05, 200, "center")
                        for seed in SEEDS:
                            theta, dz, rng = observations(t, clean, scale, noise, deriv, seed)
                            rows = rng.integers(0, n, size=(50, n))
                            try:
                                fits = bag(theta, dz, rows)
                                p = (fits != 0).mean(axis=0)
                                values = metrics(fits, p, TRUTH[system])
                                if compare:
                                    paired[seed, 1] = false_indicator(p)
                            except (np.linalg.LinAlgError, FloatingPointError):
                                values = (np.nan,) * len(METRICS)
                            writer.writerow((system, noise, n, deriv, seed, *map(csv_metric, values)))
                            if noise >= 0.05 or n <= 200:
                                stressed[seed].append(values[:3])
                            if compare:
                                try:
                                    # The listed degree-two library consists of indices 0 through 5.
                                    reduced = bag(theta[:, :6], dz, rows)
                                    paired[seed, 0] = false_indicator((reduced != 0).mean(axis=0))
                                except (np.linalg.LinAlgError, FloatingPointError):
                                    paired[seed, 0] = np.nan
    with (OUT / "misspec_A.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "high_conf_false_rate", "correct_high_conf_false_rate"))
        for seed in SEEDS:
            writer.writerow((seed, *map(csv_metric, paired[seed])))
    return np.mean(stressed, axis=1), paired


def csv_metric(value):
    return f"{value:.6f}" if np.isfinite(value) else "FAILED"


def rounded(value):
    return round(float(value), 6) if np.isfinite(value) else None


def summarize(seed_means, paired, smoke):
    draws = np.random.default_rng(0).integers(0, len(SEEDS), size=(10000, len(SEEDS)))
    means = seed_means.mean(axis=0)
    intervals = np.percentile(seed_means[draws].mean(axis=1), [2.5, 97.5], axis=0)
    pooled = {
        name: {"mean": rounded(mean), "ci95": [rounded(v) for v in bounds]}
        for name, mean, bounds in zip(METRICS[:3], means, intervals.T)
    }
    ece, precision, coverage = means
    h1 = h2 = h3 = "not_evaluated"
    if np.isfinite([ece, precision]).all():
        if precision < 0.80 and ece > 0.10:
            h1 = "supported"
        elif ece <= 0.05 and precision >= 0.85:
            h1 = "refuted"
        else:
            h1 = "inconclusive"
    if np.isfinite(coverage):
        if coverage < 0.85:
            h2 = "supported"
        elif coverage >= 0.90:
            h2 = "refuted"
        else:
            h2 = "inconclusive"
    difference = paired[:, 0] - paired[:, 1]
    p = np.nan
    if np.isfinite(difference).all():
        boot = difference[draws].mean(axis=1)
        p = 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))
        h3 = "supported" if difference.mean() > 0 and p < 0.05 else "refuted"
    return {"H1": h1, "H2": h2, "H3": h3, "pooled_stressed": pooled,
            "misspec_paired_p": rounded(p), "smoke_test_lorenz63": smoke}


def main():
    OUT.mkdir(exist_ok=True)
    trajectories = {system: trajectory(system) for system in TRUTH}
    try:
        smoke = smoke_test(trajectories)
    except (np.linalg.LinAlgError, FloatingPointError):
        smoke = False
    if smoke:
        seed_means, paired = run_grid(trajectories)
    else:
        seed_means = np.full((len(SEEDS), 3), np.nan)
        paired = np.full((len(SEEDS), 2), np.nan)
    summary = summarize(seed_means, paired, smoke)
    with (OUT / "summary_A.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not smoke:
        raise RuntimeError("LV/VDP smoke test failed before the main grid")


if __name__ == "__main__":
    main()
