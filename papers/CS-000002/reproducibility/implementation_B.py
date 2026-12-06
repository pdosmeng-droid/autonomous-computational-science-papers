#!/usr/bin/env python3.11
"""CS-C05 locked protocol, independent implementation B (NumPy/SciPy only).

Fixed interpretations of ambiguous protocol text (decided before running, never tuned):
- §3: samples are linear np.interp of the 12001-point DOP853 solution onto linspace(0, 8, N).
- §6: noise = rng.normal(0, rel*std, size=(N, 2)); the same RNG then draws the 50 bagging
  index vectors (rng.integers(0, N, N) each), so misspec/correct cells share data and resamples.
- §7: STLSQ keeps |beta| >= lam; per §4, index 0 (constant) is forced to zero on every pass
  (it remains in the library and is scored as a false feature).
- §8: the degree<=2 library is the 6 listed features (indices 0..5); "7 features" is a typo.
  The false-feature indicator covers both equations (x' true {y}; y' true {y, x}).
- §11: key smoke_test_lorenz63 stores the §12 LV+VDP smoke test (protocol defines no Lorenz-63).
- §10: bootstrap over seeds with np.random.default_rng(0); decisions use seed-mean point estimates.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

TAG, OUT = "B", "results"
LAM, B, MAXIT, NBOOT = 0.05, 50, 10, 10000
SYSTEMS, NOISES, LENS = ["LV", "VDP"], [0.0, 0.05, 0.15], [60, 200, 800]
DERIVS, SEEDS = ["center", "savgol"], list(range(12))
METRICS = ["ece", "precision_at_09", "coef_coverage", "tpr", "fpr"]
RHS = {
    "LV": (lambda t, z: [1.5 * z[0] - 1.0 * z[0] * z[1], 1.0 * z[0] * z[1] - 1.0 * z[1]], [1.0, 0.5]),
    "VDP": (lambda t, z: [z[1], 1.0 * z[1] - 1.0 * z[0] - 1.0 * z[0] ** 2 * z[1]], [1.0, 0.0]),
}
TRUE = {s: np.zeros((10, 2)) for s in SYSTEMS}  # rows: [1,x,y,x^2,xy,y^2,x^3,x^2y,xy^2,y^3]
TRUE["LV"][[1, 4], 0] = [1.5, -1.0]
TRUE["LV"][[4, 2], 1] = [1.0, -1.0]
TRUE["VDP"][2, 0] = 1.0
TRUE["VDP"][[2, 1, 7], 1] = [1.0, -1.0, -1.0]
_TRAJ = {}


def trajectory(s):
    if s not in _TRAJ:
        f, z0 = RHS[s]
        T = np.linspace(0.0, 8.0, 12001)
        sol = solve_ivp(f, (0.0, 8.0), z0, method="DOP853", t_eval=T, rtol=1e-10, atol=1e-10)
        if not sol.success:
            raise RuntimeError(f"integration failed for {s}: {sol.message}")
        Z = sol.y.T
        _TRAJ[s] = (T, Z, Z.std(axis=0))
    return _TRAJ[s]


def library(z):
    x, y = z[:, 0], z[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y,
                            x ** 3, x * x * y, x * y * y, y ** 3])


def make_data(s, rel, N, deriv, seed):
    T, Z, sd = trajectory(s)
    t = np.linspace(0.0, 8.0, N)
    z = np.column_stack([np.interp(t, T, Z[:, i]) for i in range(2)])
    rng = np.random.default_rng(seed)
    z = z + rng.normal(0.0, rel * sd, size=(N, 2))
    if deriv == "center":
        dz = np.gradient(z, t, axis=0, edge_order=2)
    elif deriv == "savgol":
        dz = savgol_filter(z, window_length=7, polyorder=3, deriv=1, delta=t[1] - t[0], axis=0)
    else:
        raise ValueError(deriv)
    return library(z), dz, rng


def stlsq(Th, y):
    c = np.linalg.lstsq(Th, y, rcond=None)[0]
    s = np.abs(c) >= LAM
    s[0] = False  # §4: no constant true term; index 0 must always be zero
    for _ in range(MAXIT):
        c = np.zeros(Th.shape[1])
        if s.any():
            c[s] = np.linalg.lstsq(Th[:, s], y, rcond=None)[0]
        c[~s] = 0.0
        ns = np.abs(c) >= LAM
        ns[0] = False  # §4
        if np.array_equal(ns, s):
            break
        s = ns
    c[np.abs(c) < LAM] = 0.0
    c[0] = 0.0  # §4
    return c


def bag(Th, dz, rng, nfeat):
    N, Th = Th.shape[0], Th[:, :nfeat]
    C = np.zeros((B, nfeat, 2))
    for b in range(B):
        idx = rng.integers(0, N, size=N)
        Tb, db = Th[idx], dz[idx]
        for e in range(2):
            C[b, :, e] = stlsq(Tb, db[:, e])
    return C


def metrics(C, tv):
    y, cnt = tv != 0, (C != 0).sum(axis=0)
    p, bins = cnt / B, np.minimum(cnt * 10 // B, 9)
    ece = 0.0
    for k in range(10):
        m = bins == k
        if m.any():
            ece += m.sum() / m.size * abs(p[m].mean() - y[m].mean())
    hc = cnt * 10 >= 9 * B
    prec = float(y[hc].mean()) if hc.any() else 0.0
    lo, hi = np.percentile(C, [2.5, 97.5], axis=0)
    cov = float(((lo[y] <= tv[y]) & (tv[y] <= hi[y])).mean())
    sel = cnt * 2 >= B
    tpr = (sel & y).sum() / y.sum()
    fpr = (sel & ~y).sum() / (~y).sum()
    return [float(ece), prec, cov, float(tpr), float(fpr)]


def high_conf_false(C, ytrue):
    cnt = (C != 0).sum(axis=0)
    return float(np.any((cnt * 10 >= 9 * B) & ~ytrue))


def smoke_test():
    ok = True
    for s in SYSTEMS:
        Th, dz, _ = make_data(s, 0.0, 800, "center", 0)
        for e in range(2):
            ok &= bool(np.array_equal(stlsq(Th, dz[:, e]) != 0, TRUE[s][:, e] != 0))
    return ok


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    spath = os.path.join(OUT, f"summary_{TAG}.json")
    smoke = smoke_test()
    if not smoke:
        with open(spath, "w") as f:
            json.dump({"H1": "not_run", "H2": "not_run", "H3": "not_run", "pooled_stressed": None,
                       "misspec_paired_p": None, "smoke_test_lorenz63": False}, f, indent=2)
        sys.exit("Smoke test (protocol 12) failed: main grid not run.")

    rows, stressed = [], []
    for s in SYSTEMS:
        for rel in NOISES:
            for N in LENS:
                for d in DERIVS:
                    cell = []
                    for seed in SEEDS:
                        try:
                            Th, dz, rng = make_data(s, rel, N, d, seed)
                            m = metrics(bag(Th, dz, rng, 10), TRUE[s])
                        except Exception as ex:  # explicit failure marking (protocol 14)
                            print(f"CELL FAILED {s},{rel},{N},{d},{seed}: {ex}", file=sys.stderr)
                            m = [float("nan")] * 5
                        rows.append([s, rel, N, d, seed] + [round(v, 6) for v in m])
                        cell.append(m[:3])
                    if rel >= 0.05 or N <= 200:
                        stressed.append(cell)
    write_csv(os.path.join(OUT, f"metrics_{TAG}.csv"),
              ["system", "noise", "N", "deriv", "seed"] + METRICS, rows)

    v = np.nanmean(np.asarray(stressed), axis=0)  # (seeds, 3): mean over stressed cells per seed
    idx = np.random.default_rng(0).integers(0, len(SEEDS), size=(NBOOT, len(SEEDS)))
    bm = v[idx].mean(axis=1)
    pooled = {}
    for j, k in enumerate(METRICS[:3]):
        lo, hi = np.percentile(bm[:, j], [2.5, 97.5])
        pooled[k] = {"mean": round(float(v[:, j].mean()), 6),
                     "ci95": [round(float(lo), 6), round(float(hi), 6)]}
    e, p, c = (float(x) for x in v.mean(axis=0))
    if p < 0.80 and e > 0.10:
        h1 = "supported"
    elif e <= 0.05 and p >= 0.85:
        h1 = "refuted"
    else:
        h1 = "inconclusive"
    h2 = "supported" if c < 0.85 else ("refuted" if c >= 0.90 else "inconclusive")

    mrows, diffs = [], []
    for seed in SEEDS:
        Th, dz, rng = make_data("VDP", 0.05, 200, "center", seed)
        hm = high_conf_false(bag(Th, dz, rng, 6), TRUE["VDP"][:6] != 0)
        Th, dz, rng = make_data("VDP", 0.05, 200, "center", seed)
        hcor = high_conf_false(bag(Th, dz, rng, 10), TRUE["VDP"] != 0)
        mrows.append([seed, round(hm, 6), round(hcor, 6)])
        diffs.append(hm - hcor)
    write_csv(os.path.join(OUT, f"misspec_{TAG}.csv"),
              ["seed", "high_conf_false_rate", "correct_high_conf_false_rate"], mrows)
    diffs = np.asarray(diffs)
    bd = diffs[idx].mean(axis=1)
    p3 = float(min(1.0, 2.0 * min(np.mean(bd <= 0), np.mean(bd >= 0))))
    h3 = "supported" if (diffs.mean() > 0 and p3 < 0.05) else "refuted"

    summary = {
        "H1": {"decision": h1, "pooled_ece": round(e, 6), "pooled_precision_at_09": round(p, 6)},
        "H2": {"decision": h2, "pooled_coef_coverage": round(c, 6)},
        "H3": {"decision": h3, "mean_paired_diff": round(float(diffs.mean()), 6),
               "bootstrap_p": round(p3, 6)},
        "pooled_stressed": pooled,
        "misspec_paired_p": round(p3, 6),
        "smoke_test_lorenz63": bool(smoke),
    }
    with open(spath, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
