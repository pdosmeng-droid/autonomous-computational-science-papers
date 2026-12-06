from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import cho_solve, cholesky, solve_triangular


PROJECT = "CS-C04"
RESULTS = Path("results")
SIZES = (10, 20, 40)
DELTAS = (0.00, 0.10, 0.25)
WEIGHTS = (0.01, 0.1, 1.0, 10.0, 100.0)
SEEDS = tuple(range(20))
METRICS = ("rmse", "coverage", "nll")
COLUMNS = ("N", "delta", "seed", "method", "lambda", *METRICS)

W0 = 1.0
ZETA = 0.10
SIGMA = 0.05
SF2 = 1.0
ELL = 1.0
RATE = np.sqrt(5.0) / ELL
FD_STEP = 1e-4
TOLERANCE = 1e-4
BOOTSTRAP_SEED = 12345
BOOTSTRAP_RESAMPLES = 1000


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_atomic(path, write_contents):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary_path = Path(stream.name)
        try:
            write_contents(stream)
            stream.close()
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def reference_solution():
    grid = np.linspace(0.0, 10.0, 2001)

    def rhs(t, state):
        y, velocity = state
        return velocity, -2.0 * ZETA * W0 * velocity - W0**2 * y

    solution = solve_ivp(
        rhs,
        (0.0, 10.0),
        (1.0, 0.0),
        method="DOP853",
        t_eval=grid,
        rtol=1e-10,
        atol=1e-12,
    )
    if not solution.success or not np.array_equal(solution.t, grid):
        raise RuntimeError(f"Incomplete reference integration: {solution.message}")
    if not np.isfinite(solution.y).all():
        raise ArithmeticError("Nonfinite reference solution")
    return grid, solution.y[0]


def lags(left, right):
    return left[:, None] - right[None, :]


def kernel_derivatives(d):
    """Signed-lag derivatives of orders 0 through 4, including their limits at 0."""
    z = RATE * np.abs(d)
    z2 = z * z
    scale = SF2 * np.exp(-z) / 3.0
    sign = np.sign(d)
    return (
        scale * (3.0 + 3.0 * z + z2),
        -scale * RATE * sign * (z + z2),
        scale * RATE**2 * (z2 - z - 1.0),
        scale * RATE**3 * sign * (3.0 * z - z2),
        scale * RATE**4 * (z2 - 5.0 * z + 3.0),
    )


def finite_difference_derivatives(d):
    """One-sided finite differences on |d|, evaluated without h^-4 cancellation.

    On the positive branch the sampled kernel is exp(-RATE*r) times a
    quadratic P(r). One scaled forward difference changes that quadratic to

        expm1(-RATE*h)/h * P(r) + exp(-RATE*h) * (P(r+h)-P(r))/h.

    The coefficient updates below evaluate this sample-difference identity.
    The stencil for derivative m uses forward differences of orders m through
    m+2, giving third-order accuracy on the smooth one-sided branch.
    """
    h = FD_STEP
    q = np.exp(-RATE * h)
    slope = np.expm1(-RATE * h) / h
    powers = [SF2 * np.array([1.0, RATE, RATE**2 / 3.0])]
    for _ in range(6):
        coefficients = powers[-1]
        _, linear, quadratic = coefficients
        polynomial_difference = np.array(
            [linear + h * quadratic, 2.0 * quadratic, 0.0]
        )
        powers.append(slope * coefficients + q * polynomial_difference)

    r = np.abs(d)
    envelope = np.exp(-RATE * r)
    orientation = np.where(d < 0.0, -1.0, 1.0)
    result = []
    for m in range(5):
        coefficients = (
            powers[m]
            - (m / 2.0) * h * powers[m + 1]
            + (m * (3.0 * m + 5.0) / 24.0) * h**2 * powers[m + 2]
        )
        values = envelope * np.polynomial.polynomial.polyval(r, coefficients)
        result.append(values * orientation if m % 2 else values)
    return tuple(result)


def operator_y(derivatives, a, b):
    k, first, second, _, _ = derivatives
    return second + a * first + b * k


def operator_operator(derivatives, a, b):
    # On a stationary kernel the derivative in the second argument is -D.
    k, _, second, _, fourth = derivatives
    return fourth + (2.0 * b - a**2) * second + b**2 * k


def operator_coefficients(delta):
    frequency = W0 * (1.0 + delta)
    return 2.0 * ZETA * frequency, frequency**2


def verify_derivatives(train_grids, collocation, test):
    distances = [lags(collocation, collocation).ravel(), lags(collocation, test).ravel()]
    for train in train_grids.values():
        distances.extend(lags(left, train).ravel() for left in (train, collocation, test))
    d = np.unique(np.concatenate(distances))
    analytic = kernel_derivatives(d)
    numerical = finite_difference_derivatives(d)

    def max_error(left, right):
        return float(np.max(np.abs(left - right)))

    errors = {
        f"derivative_{m}": max_error(analytic[m], numerical[m])
        for m in range(5)
    }
    for delta in DELTAS:
        a, b = operator_coefficients(delta)
        for label, apply in (("L_y", operator_y), ("L_L", operator_operator)):
            errors[f"{label}_delta_{delta:.2f}"] = max_error(
                apply(analytic, a, b), apply(numerical, a, b)
            )
    if not all(math.isfinite(error) and error <= TOLERANCE for error in errors.values()):
        raise ArithmeticError(f"Analytic/finite-difference disagreement: {errors}")
    return {
        "h": FD_STEP,
        "absolute_tolerance": TOLERANCE,
        "distinct_signed_lags_checked": int(d.size),
        "max_absolute_errors": errors,
    }


def posterior(covariance, cross_covariance, targets):
    """cross_covariance has test locations in rows and conditioning data in columns."""
    factor = cholesky(covariance, lower=True)
    coefficients = cho_solve((factor, True), targets)
    projected = solve_triangular(factor, cross_covariance.T, lower=True)
    variance = SF2 - np.einsum("ij,ij->j", projected, projected)
    if not np.isfinite(variance).all() or np.any(variance <= 0.0):
        raise ArithmeticError("Invalid latent posterior variance")
    return cross_covariance @ coefficients, variance, coefficients


def scores(mean, variance, truth):
    # Each column is one noise seed. Test targets are the latent reference curve.
    error = mean - truth[:, None]
    var = variance[:, None]
    values = np.column_stack(
        (
            np.sqrt(np.mean(error**2, axis=0)),
            np.mean(np.abs(error) <= 1.96 * np.sqrt(var), axis=0),
            np.mean(0.5 * np.log(2.0 * np.pi * var) + error**2 / (2.0 * var), axis=0),
        )
    )
    if values.shape != (len(SEEDS), len(METRICS)) or not np.isfinite(values).all():
        raise ArithmeticError("Invalid per-seed metrics")
    return values


def add_rows(rows, n, delta, method, weight, values):
    for seed, metrics in zip(SEEDS, values, strict=True):
        rows.append((n, delta, seed, method, weight, *map(float, metrics)))


def mean_metrics(values):
    return dict(zip(METRICS, map(float, values.mean(axis=0)), strict=True))


def paired_summary(values, baseline, bootstrap_indices):
    differences = values - baseline
    bootstrap_means = differences[bootstrap_indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, (0.025, 0.975), axis=0, method="linear")
    return {
        metric: {
            "mean": float(differences[:, index].mean()),
            "ci95": [float(low[index]), float(high[index])],
            "per_seed": differences[:, index].tolist(),
        }
        for index, metric in enumerate(METRICS)
    }


def calculate():
    reference_grid, reference_y = reference_solution()
    test = np.linspace(0.0, 10.0, 200)
    truth = np.interp(test, reference_grid, reference_y)
    collocation = np.linspace(0.0, 10.0, 50)
    train_grids = {n: np.linspace(0.0, 10.0, n) for n in SIZES}
    derivative_check = verify_derivatives(train_grids, collocation, test)
    cc = kernel_derivatives(lags(collocation, collocation))
    ct = kernel_derivatives(lags(collocation, test))
    collocation_identity = np.eye(collocation.size)
    bootstrap_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(SEEDS), size=(BOOTSTRAP_RESAMPLES, len(SEEDS))
    )

    rows = []
    cells = []
    failed_falsification_cells = []
    for n, train in train_grids.items():
        noiseless = np.interp(train, reference_grid, reference_y)
        observations = np.column_stack(
            [noiseless + np.random.default_rng(seed).normal(0.0, SIGMA, n) for seed in SEEDS]
        )
        yy = kernel_derivatives(lags(train, train))[0] + SIGMA**2 * np.eye(n)
        ty = kernel_derivatives(lags(test, train))[0]
        cy = kernel_derivatives(lags(collocation, train))
        baseline_mean, baseline_variance, baseline_coefficients = posterior(
            yy, ty, observations
        )
        baseline = scores(baseline_mean, baseline_variance, truth)
        baseline_average = mean_metrics(baseline)

        # The last RHS gives the test-mean response to a unit residual target.
        targets = np.zeros((n + collocation.size, len(SEEDS) + 1))
        targets[:n, :-1] = observations
        targets[n:, -1] = 1.0

        for delta in DELTAS:
            add_rows(rows, n, delta, "M0", None, baseline)
            a, b = operator_coefficients(delta)
            residual_train = operator_y(cy, a, b)
            residual_covariance = operator_operator(cc, a, b)
            test_cross = np.column_stack((ty, operator_y(ct, a, b).T))
            offset = (residual_train @ baseline_coefficients).mean(axis=0)
            cell = {
                "N": n,
                "delta": delta,
                "M0_mean": baseline_average,
                "M2_offset_per_seed": offset.tolist(),
                "best_lambda": None,
                "best_lambda_paired_delta_and_ci95": None,
                "best_lambda_calibration_collapse": None,
                "by_lambda": [],
            }
            for weight in WEIGHTS:
                covariance = np.block(
                    [
                        [yy, residual_train.T],
                        [residual_train, residual_covariance + collocation_identity / weight],
                    ]
                )
                responses, variance, _ = posterior(covariance, test_cross, targets)
                mean_m1 = responses[:, :-1]
                # M2 conditions on L_a y = c with the fitted c fixed for this seed.
                mean_m2 = mean_m1 + responses[:, -1:] * offset[None, :]
                m1 = scores(mean_m1, variance, truth)
                m2 = scores(mean_m2, variance, truth)
                add_rows(rows, n, delta, "M1", weight, m1)
                add_rows(rows, n, delta, "M2", weight, m2)

                average = mean_metrics(m1)
                paired = paired_summary(m1, baseline, bootstrap_indices)
                coverage_delta = paired["coverage"]
                lower, upper = coverage_delta["ci95"]
                passes = (
                    average["coverage"] >= 0.90
                    and average["nll"] <= baseline_average["nll"]
                )
                if not passes:
                    failed_falsification_cells.append(
                        {"N": n, "delta": delta, "lambda": weight}
                    )
                cell["by_lambda"].append(
                    {
                        "lambda": weight,
                        "M1_mean": average,
                        "M2_mean": mean_metrics(m2),
                        "paired_M1_minus_M0": paired,
                        "fixed_lambda_calibration_collapse": (
                            coverage_delta["mean"] < -0.05 and (upper < 0.0 or lower > 0.0)
                        ),
                        "under_exploration_at_mean_coverage": (
                            delta >= 0.10 and average["coverage"] < 0.80
                        ),
                        "under_exploration_seeds": [
                            seed for seed in SEEDS if delta >= 0.10 and m1[seed, 1] < 0.80
                        ],
                        "meets_H1_falsification_thresholds": passes,
                    }
                )
            cells.append(cell)

    summary = {
        "project": PROJECT,
        "protocol_version": "1.0",
        "implementation": "A",
        "seed_order": list(SEEDS),
        "reference_interpolation": "linear on the 2001-point DOP853 reference grid",
        "test_variance": "latent posterior variance",
        "M2_conditioning": "L_a y = c, with c fitted separately for each noise seed",
        "derivative_check": derivative_check,
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "unit": "paired noise seed",
            "interval": "percentile, linear quantiles at 0.025 and 0.975",
            "index_draws_shared_across_comparisons": True,
        },
        "best_lambda_analysis": {
            "status": "blocked",
            "reason": (
                "Section 8 specifies M1 best-lambda without a selection rule. "
                "Test-set tuning is prohibited. The paired differences, intervals, "
                "and collapse indicators are reported for every fixed lambda."
            ),
        },
        "per_cell": cells,
        "H1": {
            "decision": (
                "refuted" if not failed_falsification_cells else "not_refuted"
            ),
            "criterion_evaluated": (
                "For every N, delta, and lambda, seed-mean M1 coverage >= 0.90 "
                "and seed-mean M1 NLL <= seed-mean M0 NLL."
            ),
            "cells_failing_falsification_criterion": failed_falsification_cells,
            "scope": (
                "Decision concerns the section 2 falsification criterion on the "
                "section 5 grid. The grid perturbs natural frequency and holds the "
                "damping ratio fixed. A damping-ratio perturbation is untested."
            ),
        },
    }
    return rows, summary


def read_metrics(path):
    """Read an implementation's metric CSV by key, independent of row order."""
    indexed = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            fields = {name.strip().lower(): value for name, value in row.items()}
            method = fields["method"].strip().upper()
            weight = None
            if method != "M0":
                weight = float(fields.get("lambda", fields.get("lambda_phys", "")))
            key = (int(fields["n"]), float(fields["delta"]), int(fields["seed"]), method, weight)
            values = tuple(float(fields[name]) for name in METRICS)
            if key in indexed or not all(map(math.isfinite, values)):
                raise ValueError(f"Duplicate key or nonfinite metrics at {key}")
            indexed[key] = values
    return indexed


def reconcile(indexed_a):
    path = RESULTS / "metrics_B.csv"
    report = {"B_path": str(path), "absolute_tolerance": TOLERANCE}
    if not path.is_file():
        return dict(report, status="blocked", reason="Independent metrics_B.csv unavailable")
    try:
        report["B_sha256"] = sha256(path)
        indexed_b = read_metrics(path)
    except (OSError, UnicodeError, csv.Error, ValueError, TypeError, AttributeError, KeyError) as exc:
        return dict(report, status="blocked", reason=f"Cannot read B metrics: {exc}")
    if indexed_a.keys() != indexed_b.keys():
        return dict(
            report,
            status="blocked",
            reason="Factorial keys differ",
            missing_in_B=len(indexed_a.keys() - indexed_b.keys()),
            extra_in_B=len(indexed_b.keys() - indexed_a.keys()),
        )
    maxima = {
        name: max(abs(values[j] - indexed_b[key][j]) for key, values in indexed_a.items())
        for j, name in enumerate(METRICS)
    }
    return dict(
        report,
        status="pass" if max(maxima.values()) <= TOLERANCE else "fail",
        paired_rows=len(indexed_a),
        max_absolute_discrepancy=maxima,
    )


def main():
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }
    print(json.dumps({"environment": environment}, sort_keys=True), flush=True)
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("The locked protocol specifies Python 3.11")

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, summary = calculate()
    metrics_path = RESULTS / "metrics_A.csv"
    summary_path = RESULTS / "summary_A.json"

    def write_csv(stream):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)

    write_atomic(metrics_path, write_csv)
    indexed_a = read_metrics(metrics_path)
    expected_keys = {
        (n, delta, seed, method, weight)
        for n in SIZES
        for delta in DELTAS
        for seed in SEEDS
        for method in ("M0", "M1", "M2")
        for weight in ((None,) if method == "M0" else WEIGHTS)
    }
    if indexed_a.keys() != expected_keys:
        raise RuntimeError("Written metrics CSV does not match the locked factorial grid")
    for n, delta, seed, method, weight, *values in rows:
        if indexed_a[n, delta, seed, method, weight] != tuple(values):
            raise RuntimeError("Metric values changed during CSV serialization")

    counts = dict(sorted(Counter(key[3] for key in indexed_a).items()))
    summary.update(
        environment=environment,
        script_sha256=sha256(Path(__file__)),
        metrics_csv={
            "path": str(metrics_path),
            "rows": len(indexed_a),
            "rows_by_method": counts,
            "sha256": sha256(metrics_path),
        },
        reconciliation=reconcile(indexed_a),
    )
    write_atomic(
        summary_path,
        lambda stream: print(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
            file=stream,
        ),
    )
    print(
        json.dumps(
            {
                "metrics_csv": summary["metrics_csv"],
                "summary_json": {
                    "path": str(summary_path),
                    "N_delta_cells": len(summary["per_cell"]),
                    "sha256": sha256(summary_path),
                },
                "script_sha256": summary["script_sha256"],
                "H1": summary["H1"]["decision"],
                "best_lambda_analysis": summary["best_lambda_analysis"],
                "reconciliation": summary["reconciliation"],
            },
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
