import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T, evaluate as E
from gefs_features import GE
from history2_features import H2
import xgboost as xgb
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base()
al={'rc_dist_km':'fc_dist_km','rc_signed_dist_km':'fc_signed_dist_km','rc_speed_kmh':'fc_speed_kmh','rc_vmax_near_kt':'fc_vmax_near_kt','rc_track_vmax_kt':'fc_track_vmax_kt',
    'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
for x,y in al.items(): d[x]=d[y]
Z=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']+GE+H2
S={sid:s['mc'] for sid,s in T.build(d,1.0,200,1).items() if s['mc'] is not None}
def fold(held,seed):
    tr,te=d[d.storm_id!=held],d[d.storm_id==held]
    X=tr[Z].join(tr[R.G_BT].set_axis(R.G,axis=1))
    m=xgb.XGBRegressor(**E.XGB_PARAMS,random_state=seed).fit(X[Z+R.G],np.log10(tr.y+E.EPS))
    if held in S:
        n=len(S[held]); big=pd.concat([te[Z]]*n,ignore_index=True); big[R.G]=S[held].reshape(-1,5)
        p=np.clip(10**m.predict(big[Z+R.G])-E.EPS,0,1).reshape(n,-1).mean(0)
    else:
        p=np.clip(10**m.predict(te[Z].join(te[R.G_RC].set_axis(R.G,axis=1))[Z+R.G])-E.EPS,0,1)
    return pd.DataFrame({'storm_id':held,'fips':te.fips.values,'y':te.y.values,'pred':p})
ps=[]
for seed in (1,2,3,4):
    p=pd.concat(Parallel(n_jobs=3)(delayed(fold)(h,seed) for h in sorted(d.storm_id.unique())),ignore_index=True); ps.append(p)
    score(p,f'seed{seed}','REF',record=False)
ps.append(load('S+GE+H2:RCT-MC'))
b=ps[0][KEY+['y']].copy(); b['pred']=np.mean([b[KEY].merge(p[KEY+['pred']],on=KEY).pred.to_numpy() for p in ps],0)
save(b,'S+GE+H2:RCT-MC_5seeds'); score(b,'S+GE+H2:RCT-MC_5seeds','REF',note='report protocol: Monte Carlo + GEFS + sharper history, average of 5 XGBoost seeds')
