import sys, numpy as np, pandas as pd
sys.path.insert(0,'cnn'); sys.path.insert(0,'.')
import outage_pipeline as op
from evaluate import *
from history_features import HIST
from joblib import Parallel, delayed
d=pd.read_parquet(op.PROC/'modeling_table.parquet'); d,extra=load_extras(d)
d=d.merge(pd.read_parquet(CNN/'history_storm_county.parquet'),on=['storm_id','fips'],how='left').reset_index(drop=True)
fs=feature_sets(extra,{})
sets={'F+HIST':fs['F']['feats']+HIST,'ALL+HIST (real weather+track)':fs['ALL']['feats']+HIST,'everything':list(dict.fromkeys(fs['ALL']['feats']+fs['F']['feats']+HIST))}
storms=sorted(d.storm_id.unique())
res=Parallel(n_jobs=8)(delayed(run_fold)(d,s,n,{'feats':f},{}) for n,f in sets.items() for s in storms)
per=pd.DataFrame([r[0] for r in res])
print(per.groupby('features')[['spearman','mae']].mean().round(4))
# same-storm ceiling: random 5-fold over rows, so the model has seen other counties of the same storm
rng=np.random.default_rng(0); k=rng.integers(0,5,len(d)); p=np.zeros(len(d)); f=sets['everything']
for i in range(5):
    m=fit_xgb(d[k!=i],f,'log',False); p[k==i]=predict(m,d.loc[k==i,f],'log')
d['p']=p
print('same-storm (random rows) rho', d.groupby('storm_id').apply(lambda g:spearmanr(g.y,g.p).statistic).mean().round(4), 'mae', np.abs(d.y-d.p).groupby(d.storm_id).mean().mean().round(4))
# by storm size
st=d.groupby('storm_id').agg(sev=('y',lambda y:(y>0.2).mean()),med=('y','median'),n=('y','size'))
r=per[per.features=='F+HIST'].set_index('held_out').spearman
st['rho']=r; st['grp']=pd.cut(st.sev,[-1,0.02,0.15,1],labels=['<2% severe','2-15%','>15% severe'])
print(st.groupby('grp').agg(storms=('rho','size'),rho=('rho','mean'),med_y=('med','mean')).round(3))
