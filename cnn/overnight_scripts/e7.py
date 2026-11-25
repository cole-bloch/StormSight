import sys; sys.path.insert(0,'cnn')
from lab import *
from gfs_features import GFS
d,FH=base(); g=pd.read_parquet(CNN/'gfs_storm_county.parquet'); d=d.merge(g,on=KEY,how='left')
have=sorted(d[d.gfs_gust_max.notna()].storm_id.unique()); print(len(have),'storms with GFS')
sub=lambda p: p[p.storm_id.isin(have)]
w=d[d.storm_id.isin(have)]
print('within-storm rank corr with outage: GFS gust max %.3f, 3x3 %.3f, fc_p50 %.3f, fc_p34 %.3f; real HRRR gust_max %.3f'%tuple(w.groupby('storm_id').apply(lambda x:spearmanr(x[c],x.y).statistic).mean() for c in ('gfs_gust_max','gfs_gust_max9','fc_p50','fc_p34','gust_max')))
print('rank corr GFS gust vs real HRRR gust (within storm): %.3f ; fc_p34 vs real gust %.3f'%(w.groupby('storm_id').apply(lambda x:spearmanr(x.gfs_gust_max,x.gust_max).statistic).mean(),w.groupby('storm_id').apply(lambda x:spearmanr(x.fc_p34,x.gust_max).statistic).mean()))
ref=sub(load('REF')); score(ref,'REF [GFS storms]',note='REF scored on the 19 storms from 2021 on')
p=loso(d,FH+GFS,n_jobs=5); save(p,'H1_gfs_all'); score(sub(p),'H1_gfs [GFS storms]',ref,note='REF + GFS gust forecast (trained on all 46, GFS missing before 2021), scored on 19 storms')
p=loso(w,FH+GFS,n_jobs=5); q=loso(w,FH,n_jobs=5); score(q,'H1_ref19',note='REF trained only on the 19 storms'); score(p,'H1_gfs19','H1_ref19' if False else q,note='REF + GFS, trained and scored only on the 19 storms')
p=loso(d,FH+['gfs_gust_max','gfs_h15'],n_jobs=5); score(sub(p),'H1_gfs2 [GFS storms]',ref,note='REF + only GFS max gust and hours >= 15 m/s')
