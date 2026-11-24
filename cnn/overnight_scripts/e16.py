import sys, time; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R
from gefs_features import GE
from gfs_features import GFS
from history2_features import H2
while not (CNN/'gefs_storm_county.parquet').exists(): time.sleep(20)
time.sleep(3)
h2=pd.read_parquet(CNN/'history2_storm_county.parquet')
d,Z=R.table(); RC=Z+R.G_RC
d=d.merge(pd.read_parquet(CNN/'gefs_rolling_storm_county.parquet'),on=KEY,how='left').merge(pd.read_parquet(CNN/'gfs_rolling_storm_county.parquet'),on=KEY,how='left').merge(h2,on=KEY,how='left')
have=sorted(d[d.ge_gust_max.notna()].storm_id.unique()); w=d[d.storm_id.isin(have)]; sub=lambda p:p[p.storm_id.isin(have)]
print(len(have),'storms with GEFS; counties covered in them %.3f; median run age %.0f h'%(w.ge_gust_max.notna().mean(),w.ge_run_age_h.median()))
c=lambda a,b,x=w: x.groupby('storm_id').apply(lambda x:spearmanr(x[a],x[b],nan_policy='omit').statistic).mean()
print('within-storm rank corr: GEFS gust vs outage %.3f, vs real gust %.3f | rc_p34 vs outage %.3f, vs real gust %.3f'%(c('ge_gust_max','y'),c('ge_gust_max','gust_max'),c('rc_p34','y'),c('rc_p34','gust_max')))
both=d[d.gfs_gust_max.notna()&d.ge_gust_max.notna()]; print('on storms with both: GFS vs real gust %.3f, GEFS vs real gust %.3f'%(c('gfs_gust_max','gust_max',both),c('ge_gust_max','gust_max',both)))
p=loso(d,RC+GE,'Q1_C+GE',n_jobs=4); score('Q1_C+GE','Q1_C+GE','RCb',note='PER-COUNTY LEAD: RC + GEFS control gust (38 storms have it), scored on all 46')
score(sub(p),'Q1_C+GE [GEFS storms]',sub(load('RCb')),note='same, scored on storms with GEFS')
old=[s for s in have if int(s[-4:])<=2019]; so=lambda p:p[p.storm_id.isin(old)]
score(so(p),'Q1_C+GE [2016-2019 reforecast storms]',so(load('RCb')),note='same, scored on the 2016-2019 storms only (independent of the GFS test)')
loso(d,RC+GE+H2,'Q1_C+GE+H2',n_jobs=4); score('Q1_C+GE+H2','Q1_C+GE+H2','RCb',note='PER-COUNTY LEAD: RC + GEFS + sharper history')
loso(d,RC+GE+GFS,'Q1_C+GE+GFS',n_jobs=4); score('Q1_C+GE+GFS','Q1_C+GE+GFS','RCb',note='PER-COUNTY LEAD: RC + GEFS + GFS(2021+)')
S=R.samples(d,1.0,200)
for Zx,nm in ((Z+GE,'C+GE'),(Z+GE+H2,'C+GE+H2')):
    res=pd.concat(Parallel(n_jobs=4)(delayed(R.fold)(d,Zx,S,h) for h in sorted(d.storm_id.unique())),ignore_index=True)
    n=f'{nm}:RCT-MC'; save(res.rename(columns={'RCT-MC':'pred'}),n); score(n,n,'REF',note=f'PER-COUNTY LEAD: true-track Monte Carlo with GEFS gusts as context ({nm})')
    score(n,n+' vs RCT-MC','RCT-MC_s1.0',record=False)
# report protocol
d0,FH=base(); d0=d0.merge(pd.read_parquet(CNN/'gefs_storm_county.parquet'),on=KEY,how='left').merge(h2,on=KEY,how='left')
loso(d0,FH+GE,'Q2_S+GE',n_jobs=4); score('Q2_S+GE','Q2_S+GE','REF',note='report protocol: REF + GEFS control gust from the storm-level advisory')
d.to_parquet(LAB/'table_county_final.parquet',index=False)
