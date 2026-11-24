import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T
from gefs_features import GE
from history2_features import H2
d,FH=base(); d=d.merge(pd.read_parquet(CNN/'gefs_storm_county.parquet'),on=KEY,how='left').merge(pd.read_parquet(CNN/'history2_storm_county.parquet'),on=KEY,how='left')
have=sorted(d[d.ge_gust_max.notna()].storm_id.unique()); sub=lambda p:p[p.storm_id.isin(have)]; old=[s for s in have if int(s[-4:])<=2019]; so=lambda p:p[p.storm_id.isin(old)]; new=[s for s in have if int(s[-4:])>=2020]; sn=lambda p:p[p.storm_id.isin(new)]
p=load('Q2_S+GE'); r=load('REF')
score(sub(p),'Q2_S+GE [GEFS storms]',sub(r),note='report protocol REF+GEFS scored on the 38 storms with GEFS')
score(so(p),'Q2_S+GE [2016-2019]',so(r),note='report protocol REF+GEFS, 2016-2019 reforecast storms'); score(sn(p),'Q2_S+GE [2020-2025]',sn(r),note='report protocol REF+GEFS, operational-GEFS storms')
miss=[s for s in d.storm_id.unique() if s not in have]; sm=lambda p:p[p.storm_id.isin(miss)]
a=per_storm(sm(p)).rho.mean()-per_storm(sm(r)).rho.mean(); print('8 storms WITHOUT GEFS: rho change %.4f (should be ~0 if nothing odd)'%a)
loso(d,FH+GE+H2,'Q2_S+GE+H2',n_jobs=4); score('Q2_S+GE+H2','Q2_S+GE+H2','REF',note='report protocol: REF + GEFS + sharper history')
# placebo: GEFS features shuffled between counties within each storm
rng=np.random.default_rng(0); dp=d.copy()
for sid,g in dp.groupby('storm_id'): dp.loc[g.index,GE]=g[GE].to_numpy()[rng.permutation(len(g))]
loso(dp,FH+GE,'Q2_placebo',n_jobs=4); score('Q2_placebo','Q2_placebo','REF',note='PLACEBO: GEFS features shuffled within each storm')
al={'rc_dist_km':'fc_dist_km','rc_signed_dist_km':'fc_signed_dist_km','rc_speed_kmh':'fc_speed_kmh','rc_vmax_near_kt':'fc_vmax_near_kt','rc_track_vmax_kt':'fc_track_vmax_kt',
    'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
for x,y in al.items(): d[x]=d[y]
Zs=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']
Ss={sid:s['mc'] for sid,s in T.build(d,1.0,200,1).items() if s['mc'] is not None}
for Zx,nm in ((Zs+GE,'S+GE'),(Zs+GE+H2,'S+GE+H2')):
    res=pd.concat(Parallel(n_jobs=4)(delayed(R.fold)(d,Zx,Ss,h) for h in sorted(d.storm_id.unique())),ignore_index=True)
    for c in ('RCT-MC','RCT-PLUG'):
        n=f'{nm}:{c}'; save(res.rename(columns={c:'pred'}),n); score(n,n,'REF',note=f'report protocol: true-track model with GEFS gusts as context ({nm}), {c}')
d.to_parquet(LAB/'table_storm_final.parquet',index=False)
