import sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
from sklearn.model_selection import train_test_split
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os
RESULTS = os.environ.get('RESULTS_DIR', str(HERE.parents[1] / 'results' / 'multi_dataset'))
from run_multi_dataset import DS
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj

def mean_imp_rmse(name, rate, seed):
    d = DS[name]; df = pd.read_csv(d['path'])
    if d.get('sub'): df = df.sample(n=d['sub'], random_state=42).reset_index(drop=True)
    f = df[d['fmax']].values.astype(float); idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.25, random_state=seed)
    rng = np.random.default_rng(seed); p = rate / 100
    tm = rng.random(len(tr)) < p; sm = rng.random(len(te)) < p
    mu = f[tr[~tm]].mean(); x = f[te[sm]]
    return float(np.sqrt(np.mean((x - mu) ** 2)))

files = sorted(glob.glob(RESULTS + '/res_*.csv'))
D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
if 'error' in D: print('errors', D.error.notna().sum()); D = D[D.error.isna()]
D['rmse_mean'] = [mean_imp_rmse(n, r, s) for n, r, s in zip(D.dataset, D.missing_percent, D.seed)]
D.to_csv(RESULTS + '/all_runs.csv', index=False)
order = [n for n in DS if n in D.dataset.unique()]

# Table A: point accuracy per dataset
rows = []
for n in order:
    g = D[D.dataset == n]
    cell = g.groupby(['regressor', 'missing_percent'])[['rmse_imp_reg', 'rmse_imp_scalar', 'rmse_imp_neutro', 'rmse_mean']].mean()
    dn = 100 * (cell.rmse_imp_reg - cell.rmse_imp_neutro) / cell.rmse_imp_reg
    ds = 100 * (cell.rmse_imp_reg - cell.rmse_imp_scalar) / cell.rmse_imp_reg
    best = g.groupby('regressor').rmse_imp_reg.mean().idxmin()
    rows.append(dict(dataset=n, n_runs=len(g), r2_reg=g.r2_imp_reg.median(), best=best,
                     rmse_mean=g.rmse_mean.mean(), rmse_best=g[g.regressor == best].rmse_imp_reg.mean(),
                     d_scalar_med=ds.median(), d_neutro_med=dn.median(), win_neutro=(dn > 0).mean(),
                     p_neutro=wilcoxon(cell.rmse_imp_neutro, cell.rmse_imp_reg).pvalue,
                     p_scalar=wilcoxon(cell.rmse_imp_scalar, cell.rmse_imp_reg).pvalue))
A = pd.DataFrame(rows); A['p_neutro_holm'] = holm(A.p_neutro); A['p_scalar_holm'] = holm(A.p_scalar)
print(A.round(4).to_string())

# Table B: intervals per dataset (all runs)
rows = []
for n in order:
    g = D[D.dataset == n]
    r = dict(dataset=n)
    for m in ['neutro', 'conf', 'confg']:
        r['picp_' + m] = g['picp_' + m].median(); r['picp_mean_' + m] = g['picp_' + m].mean()
        r['mpiw_' + m] = g['mpiw_' + m].mean(); r['wis_' + m] = g['wis_' + m].mean()
    cell = g.groupby(['regressor', 'missing_percent'])[['wis_neutro', 'wis_conf', 'wis_confg']].mean()
    r['wis_ratio_neutro_conf'] = (cell.wis_neutro / cell.wis_conf).median()
    r['wis_win_neutro_vs_confg'] = (cell.wis_neutro < cell.wis_confg).mean()
    r['p_wis'] = wilcoxon(cell.wis_neutro, cell.wis_confg).pvalue
    r['cov_gap_neutro'] = (g.picp_neutro < 0.85).mean()
    rows.append(r)
B = pd.DataFrame(rows); B['p_wis_holm'] = holm(B.p_wis)
print(B.round(4).to_string())

# Friedman across datasets (N datasets, mean over regressors/rates/seeds)
def fried(cols, label):
    M = D.groupby('dataset')[cols].mean().loc[order]
    R = M.rank(axis=1)
    st = friedmanchisquare(*[M[c] for c in cols])
    k, N = len(cols), len(M); q = {3: 2.343, 4: 2.569}[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    print(label, 'avg ranks', R.mean().round(2).to_dict(), 'chi2=%.2f p=%.4f' % (st.statistic, st.pvalue), 'CD=%.2f' % cd)
    # blocks = dataset x regressor
    M2 = D.groupby(['dataset', 'regressor'])[cols].mean(); R2 = M2.rank(axis=1)
    st2 = friedmanchisquare(*[M2[c] for c in cols]); N2 = len(M2); cd2 = q * np.sqrt(k * (k + 1) / (6 * N2))
    print('   blocks dataset x regressor N=%d' % N2, R2.mean().round(2).to_dict(), 'chi2=%.1f p=%.2e CD=%.3f' % (st2.statistic, st2.pvalue, cd2))
fried(['rmse_imp_reg', 'rmse_imp_scalar', 'rmse_imp_neutro'], 'RMSE')
fried(['wis_neutro', 'wis_conf', 'wis_confg'], 'WIS')

# per regressor across datasets: neutro vs reg win rate
cell = D.groupby(['dataset', 'regressor'])[['rmse_imp_reg', 'rmse_imp_neutro', 'wis_neutro', 'wis_confg', 'picp_neutro']].mean()
cell['d'] = 100 * (cell.rmse_imp_reg - cell.rmse_imp_neutro) / cell.rmse_imp_reg
print(cell.d.unstack(0).round(1).to_string())
print((cell.wis_neutro / cell.wis_confg).unstack(0).round(2).to_string())
print(D.groupby('dataset').time_s.sum().round(0).to_dict(), D.groupby(['dataset', 'missing_percent']).picp_neutro.median().unstack().round(3).to_string())
A.to_csv(RESULTS + '/tableA.csv', index=False)
B.to_csv(RESULTS + '/tableB.csv', index=False)
