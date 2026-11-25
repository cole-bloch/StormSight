import sys, time; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R
from gfs_features import GFS
while not (CNN/'gfs_rolling_storm_county.parquet').exists(): time.sleep(20)
time.sleep(3)
d,Z=R.table(); RC=Z+R.G_RC
d=d.merge(pd.read_parquet(CNN/'gfs_rolling_storm_county.parquet'),on=KEY,how='left')
have=sorted(d[d.gfs_gust_max.notna()].storm_id.unique()); w=d[d.storm_id.isin(have)]; sub=lambda p:p[p.storm_id.isin(have)]
print(len(have),'storms; share of their counties with GFS',w.gfs_gust_max.notna().mean().round(3))
c=lambda a,b: w.groupby('storm_id').apply(lambda x:spearmanr(x[a],x[b],nan_policy='omit').statistic).mean()
print('within-storm rank corr with outage: GFS gust %.3f rc_p50 %.3f rc_p34 %.3f | GFS gust vs real gust %.3f, rc_p34 vs real gust %.3f'%(c('gfs_gust_max','y'),c('rc_p50','y'),c('rc_p34','y'),c('gfs_gust_max','gust_max'),c('rc_p34','gust_max')))
ref=sub(load('RCb')); score(ref,'RC [GFS storms]',note='PER-COUNTY LEAD RC on the 19 storms from 2021')
p=loso(d,RC+GFS,n_jobs=4); save(p,'H2_gfs_rc_all'); score(sub(p),'H2_gfs_rc [GFS storms]',ref,note='PER-COUNTY LEAD: RC + GFS gusts from the run at each county advisory (trained on 46, scored on 19)')
q=loso(w,RC,n_jobs=4); p=loso(w,RC+GFS,n_jobs=4); score(q,'H2_rc19',note='RC trained only on the 19 storms'); score(p,'H2_gfs_rc19',q,note='RC + GFS trained and scored only on the 19 storms')
