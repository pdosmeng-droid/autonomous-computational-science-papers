#!/usr/bin/env python3
"""探索性（非预注册）灵敏度分析：检验固定超参是否是过度覆盖的来源。
阴性对照（固定 sf2=1,ell=1）已知覆盖~0.98-0.99；此处用 ML-II 拟合超参，
看经验覆盖是否回落到名义 0.95 附近或出现欠覆盖。结果标注 EXPLORATORY。"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import csv, json, hashlib, pathlib, platform

W0, ZETA, NOISE_SD = 1.0, 0.10, 0.05
T1 = 10.0
rng_truth = np.linspace(0, T1, 2001)
def true_sol(t):
    def f(t, y): return [y[1], -2*ZETA*W0*y[1]-W0**2*y[0]]
    s = solve_ivp(f, [0, T1], [1.0, 0.0], t_eval=rng_truth, method="DOP853", rtol=1e-10, atol=1e-12)
    return np.interp(t, s.t, s.y[0])
def matern52(t1, t2, sf2, ell):
    r = np.abs(t1[:, None]-t2[None, :])/ell
    return sf2*(1+np.sqrt(5)*r+5*r**2/3)*np.exp(-np.sqrt(5)*r)

rows=[]
for N in (10,20,40):
    for seed in range(20):
        rng=np.random.default_rng(seed)
        t_obs=np.linspace(0,T1,N); y_obs=true_sol(t_obs)+rng.normal(0,NOISE_SD,N)
        t_te=np.linspace(0,T1,200); y_te=true_sol(t_te)
        # 固定超参 M0
        K=matern52(t_obs,t_obs,1.0,1.0)+NOISE_SD**2*np.eye(N)
        mu_fix=matern52(t_te,t_obs,1.0,1.0)@np.linalg.solve(K,y_obs)
        Kst=matern52(t_te,t_obs,1.0,1.0); var_fix=1.0-np.einsum('ij,ij->i',Kst,np.linalg.solve(K,Kst.T).T)
        cov_fix=np.mean(np.abs(mu_fix-y_te)<=1.96*np.sqrt(np.maximum(var_fix,1e-12)))
        # ML-II 拟合超参（探索性）
        def nll(theta):
            sf2,ell=np.exp(theta)
            K=matern52(t_obs,t_obs,sf2,ell)+NOISE_SD**2*np.eye(N)
            try: L=np.linalg.cholesky(K)
            except np.linalg.LinAlgError: return 1e9
            a=np.linalg.solve(L,y_obs)
            return 0.5*a@a+np.log(np.diag(L)).sum()+0.5*N*np.log(2*np.pi)
        best=None
        for s0 in [(0.0,0.0),(np.log(0.5),np.log(0.5)),(np.log(2.0),np.log(2.0))]:
            r=minimize(nll,s0,method="Nelder-Mead",options={"maxiter":300})
            if best is None or r.fun<best.fun: best=r
        sf2_ml,ell_ml=np.exp(best.x)
        K=matern52(t_obs,t_obs,sf2_ml,ell_ml)+NOISE_SD**2*np.eye(N)
        mu_ml=matern52(t_te,t_obs,sf2_ml,ell_ml)@np.linalg.solve(K,y_obs)
        Kstm=matern52(t_te,t_obs,sf2_ml,ell_ml); var_ml=sf2_ml-np.einsum('ij,ij->i',Kstm,np.linalg.solve(K,Kstm.T).T)
        cov_ml=np.mean(np.abs(mu_ml-y_te)<=1.96*np.sqrt(np.maximum(var_ml,1e-12)))
        rows.append({"N":N,"seed":seed,"coverage_fixed":round(float(cov_fix),4),"coverage_MLII":round(float(cov_ml),4),"sf2_ml":round(float(sf2_ml),4),"ell_ml":round(float(ell_ml),4)})

out=pathlib.Path("results/exploratory.csv")
with open(out,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
summary={}
for N in (10,20,40):
    sub=[r for r in rows if r["N"]==N]
    summary[str(N)]={"mean_coverage_fixed":round(np.mean([r["coverage_fixed"] for r in sub]),4),
                     "mean_coverage_MLII":round(np.mean([r["coverage_MLII"] for r in sub]),4),
                     "mean_sf2_ml":round(np.mean([r["sf2_ml"] for r in sub]),4),
                     "mean_ell_ml":round(np.mean([r["ell_ml"] for r in sub]),4)}
p=pathlib.Path("results/exploratory_summary.json")
p.write_text(json.dumps({"status":"EXPLORATORY_NOT_PREREGISTERED","summary":summary},indent=2))
print("python",platform.python_version(),"numpy",np.__version__)
print(json.dumps(summary,indent=2))
print("sha256",hashlib.sha256(out.read_bytes()).hexdigest()[:16])
