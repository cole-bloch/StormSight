import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T
from gefs_features import GE
from history2_features import H2
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base()
f=pd.read_parquet(CNN/'gefs_filled_storm_county.parquet')
d=d.drop(columns=GE+['ge_run_age_h']).merge(f[KEY+GE+['ge_filled']],on=KEY,how='left')
fill=sorted(d[d.ge_filled==1].storm_id.unique()); sf=lambda p:p[p.storm_id.isin(fill)]; print(len(fill),'filled storms; coverage now',d.ge_gust_max.notna().mean().round(3))
p=loso(d,FH+GE+H2,'X1_S+GEfill+H2',n_jobs=8); score(p,'X1_S+GEfill+H2','Q2_S+GE+H2',note='report protocol: REF + GEFS (8 storms of 2020 filled from the old 1-degree GEFS) + sharper history; vs unfilled')
score(sf(p),'X1 [8 filled storms]',sf(load('Q2_S+GE+H2')),record=False); score(sf(p),'X1 [8 filled storms] vs REF',sf(load('REF')),record=False)
al={'rc_dist_km':'fc_dist_km','rc_signed_dist_km':'fc_signed_dist_km','rc_speed_kmh':'fc_speed_kmh','rc_vmax_near_kt':'fc_vmax_near_kt','rc_track_vmax_kt':'fc_track_vmax_kt',
    'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
for x,y in al.items(): d[x]=d[y]
Zs=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']+GE+H2
Ss={sid:s['mc'] for sid,s in T.build(d,1.0,200,1).items() if s['mc'] is not None}
res=pd.concat(Parallel(n_jobs=8)(delayed(R.fold)(d,Zs,Ss,h) for h in sorted(d.storm_id.unique())),ignore_index=True)
save(res.rename(columns={'RCT-MC':'pred'}),'X1_S+GEfill+H2:RCT-MC'); score('X1_S+GEfill+H2:RCT-MC','X1_S+GEfill+H2:RCT-MC','REF',note='report protocol: Monte Carlo + filled GEFS + sharper history')
score('X1_S+GEfill+H2:RCT-MC','X1 MC vs unfilled MC','S+GE+H2:RCT-MC',record=False)
d.to_parquet(LAB/'table_storm_filled.parquet',index=False)
c=pd.read_parquet(LAB/'table_county_final.parquet'); f=pd.read_parquet(CNN/'gefs_rolling_filled_storm_county.parquet')
c=c.drop(columns=GE+['ge_run_age_h']).merge(f[KEY+GE+['ge_filled']],on=KEY,how='left'); _,Z=R.table()
Sc=R.samples(c,1.0,200)
res=pd.concat(Parallel(n_jobs=8)(delayed(R.fold)(c,Z+GE+H2,Sc,h) for h in sorted(c.storm_id.unique())),ignore_index=True)
save(res.rename(columns={'RCT-MC':'pred'}),'X1_C+GEfill+H2:RCT-MC'); score('X1_C+GEfill+H2:RCT-MC','X1_C+GEfill+H2:RCT-MC','REF',note='PER-COUNTY LEAD: Monte Carlo + filled GEFS + sharper history')
score('X1_C+GEfill+H2:RCT-MC','X1 C MC vs unfilled','C+GE+H2:RCT-MC',record=False)
c.to_parquet(LAB/'table_county_filled.parquet',index=False)
