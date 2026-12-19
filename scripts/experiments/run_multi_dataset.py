import sys, json, time, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
REPO = str(__import__('pathlib').Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO + '/src')
from rnis.core.neutro_protocol import run_level

DS = {
 'LifeStyle_noleak': dict(path=f'{REPO}/data/Life_Style_Data_numeric.csv', target='Calories_Burned', fmax='Session_Duration (hours)', drop=['cal_balance','expected_burn']),
 'Concrete': dict(path=f'{REPO}/data/Concrete_numeric.csv', target='strength', fmax='cement', drop=[]),
 'Wine_white': dict(path=f'{REPO}/data/Wine_white_numeric.csv', target='quality', fmax='alcohol', drop=[]),
 'Wine_red': dict(path=f'{REPO}/data/Wine_red_numeric.csv', target='quality', fmax='alcohol', drop=[]),
 'Abalone': dict(path=f'{REPO}/data/Abalone_numeric.csv', target='Rings', fmax='Shell_weight', drop=[]),
 'California_5k': dict(path=f'{REPO}/data/California_Housing_numeric.csv', target='median house value', fmax='median_income', drop=[], sub=5000),
 'Adult': dict(path=f'{REPO}/data/adult_numeric.csv', target='income', fmax='education.num', drop=['education']),
}
KEEP=['missing_percent','regressor','seed','K','rmse_imp_reg','mae_imp_reg','r2_imp_reg','rmse_imp_scalar','mae_imp_scalar','r2_imp_scalar',
 'rmse_imp_neutro','mae_imp_neutro','r2_imp_neutro','picp_neutro','mpiw_neutro','wis_neutro','picp_conf','mpiw_conf','wis_conf',
 'picp_confg','mpiw_confg','wis_confg','rmse_target_base','rmse_target_neutro']
def one(df,cfg,rate,reg,seed):
    t=time.time()
    try:
        r=run_level(df,cfg,rate=rate,regressor_name=reg,seed=seed)
        o={k:r[k] for k in KEEP}; o['I_mean']=float(np.mean(r['tif_per_group'][:,1])); o['shift_absmax']=float(np.max(np.abs(r['shift_per_group']))); o['shrink_rho']=r.get('shrink_rho',1.0)
    except Exception as e:
        o=dict(missing_percent=rate,regressor=reg,seed=seed,error=repr(e)[:200])
    o['time_s']=time.time()-t; return o
if __name__=='__main__':
    name=sys.argv[1]; regs=sys.argv[2].split(',') if len(sys.argv)>2 and sys.argv[2]!='all' else None
    seeds=int(sys.argv[3]) if len(sys.argv)>3 else 10; rates=[int(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else list(range(10,80,10))
    nj=int(os.environ.get('NJ','4'))
    cfg=json.load(open(f'{REPO}/config.json')); d=DS[name]
    df=pd.read_csv(d['path'])
    if d.get('sub'): df=df.sample(n=d['sub'],random_state=42).reset_index(drop=True)
    cfg.update(target_main=d['target'],feature_max_corr=d['fmax'],drop_columns=d['drop'])
    if os.environ.get('BETA'): cfg.setdefault('neutrosophic', {})['beta'] = float(os.environ['BETA'])
    if os.environ.get('WIDTH_MODE'): cfg.setdefault('fitness', {})['width_mode'] = os.environ['WIDTH_MODE']
    if os.environ.get('LAMBDA'): cfg.setdefault('fitness', {})['lambda'] = float(os.environ['LAMBDA'])
    if os.environ.get('CENTRE_MODE'): cfg.setdefault('fitness', {})['centre_mode'] = os.environ['CENTRE_MODE']
    seed0=int(os.environ.get('SEED0','42'))
    regs=regs or cfg['phase2_regressors']
    tasks=[(rate,reg,s) for rate in rates for reg in regs for s in range(seed0,seed0+seeds)]
    out=Parallel(n_jobs=nj,verbose=0)(delayed(one)(df,cfg,*t) for t in tasks)
    o=pd.DataFrame(out); o.insert(0,'dataset',name); o.insert(1,'beta',cfg.get('neutrosophic',{}).get('beta',0.1))
    fn=sys.argv[5] if len(sys.argv)>5 else f'res_{name}.csv'; o.to_csv(fn,index=False)
    print(name,len(o),'err',o.get('error',pd.Series()).notna().sum(),'time',o.time_s.sum().round(1))
    print(o.groupby('regressor').time_s.mean().round(2).to_dict())
