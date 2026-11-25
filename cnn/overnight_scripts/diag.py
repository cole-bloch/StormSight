import sys, numpy as np, pandas as pd
sys.path.insert(0,'cnn'); sys.path.insert(0,'.')
import outage_pipeline as op
from evaluate import *
from history_features import HIST
from joblib import Parallel, delayed
d=pd.read_parquet(op.PROC/'modeling_table.parquet'); d,extra=load_extras(d)
d=d.merge(pd.read_parquet(CNN/'history_storm_county.parquet'),on=['storm_id','fips'],how='left').reset_index(drop=True)
fs=feature_sets(extra,{}); f=fs['ALL']['feats']+HIST
storms=sorted(d.storm_id.unique())
res=Parallel(n_jobs=8)(delayed(run_fold)(d,s,'o',{'feats':f},{}) for s in storms)
o=pd.concat([r[1] for r in res]).rename(columns={'pred':'oracle_wx'})[['storm_id','fips','oracle_wx']]
m=pd.read_parquet(CNN/'mc/predictions_s1.0.parquet')
t=pd.read_parquet(CNN/'transformer/pred_attn.parquet').rename(columns={'pred':'tf'})[['storm_id','fips','tf']]
m=m.merge(t,on=['storm_id','fips']).merge(o,on=['storm_id','fips']).merge(d[['storm_id','fips','name','year','state','fc_p50','fc_dist_km','dist_km']],on=['storm_id','fips'])
m['blend']=(m.REF+m.tf+m['TRUTH-MC'])/3
THR=0.2; m['hit']=m.y>THR; K=m.hit.sum()
def pooled(c): return m.nlargest(K,c).hit.mean()
def perstorm(c):  # flag, in each storm, as many counties as were truly hit in that storm
    return sum(g.nlargest(int(g.hit.sum()),c).hit.sum() for _,g in m.groupby('storm_id'))/K
for c in ('REF','blend','oracle_wx'):
    print(c,'pooled hit rate',round(pooled(c),3),'| knowing how many per storm',round(perstorm(c),3))
thr=m.nlargest(K,'blend').blend.min(); m['flag']=m.blend>=thr
s=m.groupby(['storm_id','name','year']).agg(n=('hit','size'),hit=('hit','sum'),flag=('flag','sum'),both=('hit',lambda x:0)).reset_index()
s['both']=m[m.hit&m.flag].groupby('storm_id').size().reindex(s.storm_id).fillna(0).to_numpy()
s['missed']=s.hit-s.both; s['false']=s.flag-s.both
print(s.sort_values('missed',ascending=False).head(12)[['name','year','n','hit','flag','missed','false']].to_string(index=False))
print('total missed',s.missed.sum(),'false',s['false'].sum(),'| top5 storms share of missed',round(s.missed.nlargest(5).sum()/s.missed.sum(),2),'of false',round(s['false'].nlargest(5).sum()/s['false'].sum(),2))
print(s.sort_values('false',ascending=False).head(6)[['name','year','n','hit','flag','missed','false']].to_string(index=False))
mi=m[m.hit&~m.flag]; fa=m[~m.hit&m.flag]; ok=m[m.hit&m.flag]
for nme,g in (('caught',ok),('missed',mi),('false alarm',fa)):
    print(nme,len(g),'median fc p50',g.fc_p50.median().round(1),'fc dist',g.fc_dist_km.median().round(0),'true dist',g.dist_km.median().round(0),'median y',g.y.median().round(3),'median pred',g.blend.median().round(3))
print('missed with fc_p50<5%:',round((mi.fc_p50<5).mean(),2),' false alarms with y in 0.1-0.2:',round(fa.y.between(0.1,0.2).mean(),2),' y<0.05:',round((fa.y<0.05).mean(),2))
