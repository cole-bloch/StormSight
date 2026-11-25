import sys; sys.path.insert(0,'cnn')
from lab import *
d,FH=base()
r=pd.read_parquet(CNN/'rolling_storm_county.parquet'); d=d.merge(r,on=KEY,how='left')
d[['rc_p34','rc_p50','rc_p64']]=d[['rc_p34','rc_p50','rc_p64']].fillna(0)
fc=pd.read_parquet(CNN/'forecast_storm_county.parquet')[KEY+['fc_advisory_issued']]; d=d.merge(fc,on=KEY,how='left')
dt=(d.rc_issued-d.fc_advisory_issued).dt.total_seconds()/3600
print('advisory later than storm-level one: %.2f, earlier: %.2f, same: %.2f; median shift of those later %.0f h, earlier %.0f h'%((dt>0).mean(),(dt<0).mean(),(dt==0).mean(),dt[dt>0].median(),dt[dt<0].median()))
print('had 36h notice',d.rc_had_notice.mean().round(3),'| corr rc_p50 vs y (within storm mean)',d.groupby('storm_id').apply(lambda g:spearmanr(g.rc_p50,g.y).statistic).mean().round(3),'fc_p50',d.groupby('storm_id').apply(lambda g:spearmanr(g.fc_p50,g.y).statistic).mean().round(3))
sev=d.y>0.2
print('severe counties: median fc_p50 %.1f rc_p50 %.1f ; fc_dist %.0f rc_dist %.0f true %.0f'%(d.fc_p50[sev].median(),d.rc_p50[sev].median(),d.fc_dist_km[sev].median(),d.rc_dist_km[sev].median(),d.dist_km[sev].median()))
RC=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+['rc_dist_km','rc_signed_dist_km','rc_speed_kmh','rc_vmax_near_kt','rc_track_vmax_kt','rc_vmax_now_kt','rc_pmin_now_mb','rc_lead_h','rc_notice_h','rc_p34','rc_p50','rc_p64']
RCx=[c for c in RC if c not in FH]
d.to_parquet(LAB/'table_rc.parquet',index=False)
loso(d,RC,'B1_rolling'); score('B1_rolling','B1_rolling','REF',note='PER-COUNTY LEAD: forecast features from the advisory 36 h before the storm reaches each county')
loso(d,FH+RCx,'B2_both'); score('B2_both','B2_both','REF',note='PER-COUNTY LEAD: REF + per-county-lead features')
loso(d,RC,'B1_rolling_s5',seeds=range(5)); score('B1_rolling_s5','B1_rolling_s5','REF',note='B1 with 5 seeds')
p=load('B1_rolling').merge(d[KEY+['name']],on=KEY); q=load('REF').merge(d[KEY+['name']],on=KEY)
a=per_storm(p).rho-per_storm(q).rho; nm=d.drop_duplicates('storm_id').set_index('storm_id').name
print((a.sort_values().rename(index=nm)).round(3).iloc[list(range(6))+list(range(-8,0))].to_string())
