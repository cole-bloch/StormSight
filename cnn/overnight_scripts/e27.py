import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T
from gefs_features import GE
from history2_features import H2
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base()
# intensity-corrected gust: keep GEFS's pattern of where the gusts are, rescale it to the NHC forecast intensity
d['ge_storm_max']=d.groupby('storm_id').ge_gust_max9.transform('max')
d['ge_rel']=d.ge_gust_max/d.ge_storm_max
d['ge_corr']=d.ge_rel*d.fc_track_vmax_kt
d['ge_ratio']=d.fc_track_vmax_kt*0.5144/d.ge_storm_max           # how much weaker the model storm is than the official forecast
GC=['ge_storm_max','ge_rel','ge_corr','ge_ratio']
print(d.drop_duplicates('storm_id')[['name','fc_track_vmax_kt','ge_storm_max','ge_ratio']].dropna().sort_values('ge_ratio').round(2).iloc[[0,1,-3,-2,-1]].to_string(index=False))
loso(d,FH+GE+H2+GC,'Y1_S+gecorr',n_jobs=6); score('Y1_S+gecorr','Y1_S+gecorr','Q2_S+GE+H2',note='report protocol: + GEFS gust rescaled to the NHC forecast intensity')
al={'rc_dist_km':'fc_dist_km','rc_signed_dist_km':'fc_signed_dist_km','rc_speed_kmh':'fc_speed_kmh','rc_vmax_near_kt':'fc_vmax_near_kt','rc_track_vmax_kt':'fc_track_vmax_kt',
    'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
for x,y in al.items(): d[x]=d[y]
Zs=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']+GE+H2+GC
Ss={sid:s['mc'] for sid,s in T.build(d,1.0,200,1).items() if s['mc'] is not None}
res=pd.concat(Parallel(n_jobs=6)(delayed(R.fold)(d,Zs,Ss,h) for h in sorted(d.storm_id.unique())),ignore_index=True)
save(res.rename(columns={'RCT-MC':'pred'}),'Y1_S+gecorr:RCT-MC'); score('Y1_S+gecorr:RCT-MC','Y1_S+gecorr:RCT-MC','S+GE+H2:RCT-MC',note='report protocol Monte Carlo: + GEFS gust rescaled to NHC intensity')
