import csv, hashlib, json, os, platform
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve

W0, ZETA, SF2, ELL, NOISE_SD = 1.0, 0.10, 1.0, 1.0, 0.05
SIG2 = NOISE_SD**2
NS, DELTAS, SEEDS = (10, 20, 40), (0.00, 0.10, 0.25), tuple(range(20))
LAMS = (0.01, 0.1, 1.0, 10.0, 100.0)
MC, NTEST, NBOOT, BSEED, T1 = 50, 200, 1000, 12345, 10.0
A = np.sqrt(5.0) / ELL
OUT = "./results"


def truth():
    tg = np.linspace(0.0, T1, 2001)
    sol = solve_ivp(lambda t, u: [u[1], -2 * ZETA * W0 * u[1] - W0**2 * u[0]], (0.0, T1), [1.0, 0.0],
                    method="DOP853", t_eval=tg, rtol=1e-10, atol=1e-12)
    return CubicSpline(tg, sol.y[0])


def kder(tau):
    r = np.abs(tau)
    e = np.exp(-A * r)
    k0 = SF2 * (1 + A * r + A**2 * r**2 / 3) * e
    k1 = -SF2 * (A**2 / 3) * tau * (1 + A * r) * e
    k2 = -SF2 * (A**2 / 3) * (1 + A * r - A**2 * r**2) * e
    k4 = SF2 * A**4 * (1 - 5 * A * r / 3 + A**2 * r**2 / 3) * e
    return k0, k1, k2, k4


def K(x, z):
    return kder(x[:, None] - z[None, :])[0]


def LK(s, t, b, c):
    k0, k1, k2, _ = kder(s[:, None] - t[None, :])
    return k2 + b * k1 + c * k0


def LLK(s, s2, b, c):
    k0, _, k2, k4 = kder(s[:, None] - s2[None, :])
    return k4 + (2 * c - b**2) * k2 + c**2 * k0


def predict(Ktr, z, Ks):
    cf = cho_factor(Ktr, lower=True)
    mu = Ks.T @ cho_solve(cf, z)
    var = SF2 - np.sum(Ks * cho_solve(cf, Ks), axis=0)
    return mu, np.maximum(var, 1e-12)


def metrics(mu, var, y):
    err = y - mu
    rmse = float(np.sqrt(np.mean(err**2)))
    cov = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(var)))
    nll = float(np.mean(0.5 * np.log(2 * np.pi * var) + err**2 / (2 * var)))
    return rmse, cov, nll


def run():
    ys = truth()
    xs, sc = np.linspace(0.0, T1, NTEST), np.linspace(0.0, T1, MC)
    yx = ys(xs)
    rows = []
    for N in NS:
        t = np.linspace(0.0, T1, N)
        ft, Kff, Kfx = ys(t), K(t, t) + SIG2 * np.eye(N), K(t, xs)
        cff = cho_factor(Kff, lower=True)
        for d in DELTAS:
            wa = W0 * (1 + d)
            b, c = 2 * ZETA * wa, wa**2
            Klf, Kll, Klx = LK(sc, t, b, c), LLK(sc, sc, b, c), LK(sc, xs, b, c)
            Ks = np.vstack([Kfx, Klx])
            for seed in SEEDS:
                y = ft + np.random.default_rng(seed).normal(0.0, NOISE_SD, N)
                rows.append((N, d, seed, "M0", None) + metrics(*predict(Kff, y, Kfx), yx))
                chat = float(np.mean(Klf @ cho_solve(cff, y)))
                for lam in LAMS:
                    Kt = np.block([[Kff, Klf.T], [Klf, Kll + np.eye(MC) / lam]])
                    for m, off in (("M1", 0.0), ("M2", chat)):
                        z = np.concatenate([y, np.full(MC, off)])
                        rows.append((N, d, seed, m, lam) + metrics(*predict(Kt, z, Ks), yx))
    return rows


def summarize(rows):
    g = {}
    for N, d, _, m, lam, r, cv, nl in rows:
        g.setdefault((N, d, m, lam), []).append((r, cv, nl))
    g = {k: np.array(v) for k, v in g.items()}
    cells = []
    for N in NS:
        for d in DELTAS:
            m0 = g[(N, d, "M0", None)]
            bl = {m: min(LAMS, key=lambda lm: g[(N, d, m, lm)][:, 2].mean()) for m in ("M1", "M2")}
            m1, m2 = g[(N, d, "M1", bl["M1"])], g[(N, d, "M2", bl["M2"])]
            diff = m1[:, 1] - m0[:, 1]
            idx = np.random.default_rng(BSEED).integers(0, len(diff), (NBOOT, len(diff)))
            boot = diff[idx].mean(axis=1)
            c = {"N": N, "delta": d, "best_lambda_M1": bl["M1"], "best_lambda_M2": bl["M2"]}
            for name, a in (("M0", m0), ("M1", m1), ("M2", m2)):
                c.update({f"rmse_{name}": float(a[:, 0].mean()), f"cov_{name}": float(a[:, 1].mean()),
                          f"nll_{name}": float(a[:, 2].mean())})
            c["cov_M1_by_lambda"] = {str(lm): float(g[(N, d, "M1", lm)][:, 1].mean()) for lm in LAMS}
            c["nll_M1_by_lambda"] = {str(lm): float(g[(N, d, "M1", lm)][:, 2].mean()) for lm in LAMS}
            c["Delta_mean"] = float(diff.mean())
            c["Delta_CI95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
            c["calib_improved"] = bool(abs(c["cov_M1"] - 0.95) < abs(c["cov_M0"] - 0.95)
                                       and c["nll_M1"] <= c["nll_M0"])
            c["overconfident"] = bool(c["cov_M1"] < 0.80)
            c["robust"] = bool(c["cov_M1"] >= 0.90 and c["nll_M1"] <= c["nll_M0"])
            cells.append(c)
    exact = [c for c in cells if c["delta"] == 0.0]
    mis = [c for c in cells if c["delta"] >= 0.10]
    sup = all(c["calib_improved"] for c in exact) and all(c["overconfident"] for c in mis)
    ref = all(c["robust"] for c in cells)
    verdict = "refuted" if ref else ("supported" if sup else "inconclusive")
    h1 = {"verdict": verdict, "supported": bool(sup), "refuted": bool(ref),
          "rule_supported": "delta=0: |cov_M1-0.95|<|cov_M0-0.95| and nll_M1<=nll_M0 for all N; "
                            "delta>=0.10: cov_M1<0.80 for all N",
          "rule_refuted": "all cells: cov_M1>=0.90 and nll_M1<=nll_M0"}
    proto = {"w0": W0, "zeta": ZETA, "sf2": SF2, "ell": ELL, "sigma2": SIG2, "Mc": MC,
             "lambdas": list(LAMS), "deltas": list(DELTAS), "N": list(NS), "n_seeds": len(SEEDS),
             "n_test": NTEST, "n_boot": NBOOT, "boot_seed": BSEED,
             "lambda_selection": "per (N,delta): argmin mean test NLL over seeds",
             "predictive_variance": "latent f, no noise term", "M2_offset": "mean_j E[L_a y(s_j)|y] under M0"}
    return {"protocol": proto, "cells": cells, "H1": h1}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = run()
    path = os.path.join(OUT, "metrics_B.csv")
    fmt = lambda v: "" if v is None else (f"{v:.10g}" if isinstance(v, float) else str(v))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["N", "delta", "seed", "method", "lambda", "rmse", "coverage", "nll"])
        w.writerows([[fmt(v) for v in r] for r in rows])
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    summ = summarize(rows)
    summ["n_rows"], summ["csv_sha256"] = len(rows), sha
    with open(os.path.join(OUT, "summary_B.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    print(f"python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | {platform.platform()}")
    print(f"rows={len(rows)} sha256(metrics_B.csv)={sha} H1={summ['H1']['verdict']}")


if __name__ == "__main__":
    main()
