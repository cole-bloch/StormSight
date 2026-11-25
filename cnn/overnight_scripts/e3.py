import sys, pickle, time; sys.path.insert(0,'cnn')
from lab import *
from radii_features import RW
while len(open(LAB/'rolling2.log').read().split('advisories,'))<47: time.sleep(10)
time.sleep(5)
d,FH=base()
d=d.merge(pd.read_parquet(CNN/'radii_storm_county.parquet'),on=KEY,how='left')
# storm-level advisory: distance to the WHOLE forecast track (also the part forecast below 34 kt)
tr=pickle.loads((CNN/'mc/tracks.pkl').read_bytes()); FT=['ft_dist_km','ft_signed_km','ft_v_kt','ft_notice_h']
d[FT]=np.nan
for sid,g in d.groupby('storm_id'):
    if sid not in tr: continue
    a=tr[sid]; dist,side,A,_,tn=op._nearest_on_track(g[['cx','cy']].to_numpy(),a['F'],a['vmax'][:,None],a['T'],np.ones(len(a['vmax']),bool))
    d.loc[g.index,FT]=np.c_[dist/1000,side*dist/1000,A[:,0],(tn-np.datetime64(a['synoptic']))/np.timedelta64(1,'h')]
loso(d,FH+RW,'C1_radii'); score('C1_radii','C1_radii','REF',note='REF + forecast wind radii features (storm size, wind-field peak, hours of wind)')
loso(d,FH+FT,'C2_fulltrack'); score('C2_fulltrack','C2_fulltrack','REF',note='REF + distance/wind/arrival time on the whole forecast track incl. <34 kt part')
loso(d,FH+RW+FT,'C3_radii+full'); score('C3_radii+full','C3_radii+full','REF',note='REF + radii + full track')
r=pd.read_parquet(CNN/'rolling_storm_county.parquet'); d=d.merge(r,on=KEY,how='left')
d[['rc_p34','rc_p50','rc_p64']]=d[['rc_p34','rc_p50','rc_p64']].fillna(0)
RCx=['rc_dist_km','rc_signed_dist_km','rc_speed_kmh','rc_vmax_near_kt','rc_track_vmax_kt','rc_vmax_now_kt','rc_pmin_now_mb','rc_lead_h','rc_notice_h','rc_p34','rc_p50','rc_p64','rc_distfull_km','rc_signedfull_km','rc_vfull_kt']
RC=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+RCx
fc=pd.read_parquet(CNN/'forecast_storm_county.parquet')[KEY+['fc_advisory_issued']]; d=d.merge(fc,on=KEY,how='left')
dt=(d.rc_issued-d.fc_advisory_issued).dt.total_seconds()/3600
print('v2 rule: later %.2f earlier %.2f same %.2f; median later shift %.0f h; had notice %.2f'%((dt>0).mean(),(dt<0).mean(),(dt==0).mean(),dt[dt>0].median(),d.rc_had_notice.mean()))
loso(d,RC,'B3_rolling_v2'); score('B3_rolling_v2','B3_rolling_v2','REF',note='PER-COUNTY LEAD v2 (arrival time from whole forecast track), replaces fc features')
loso(d,FH+RCx,'B4_both_v2'); score('B4_both_v2','B4_both_v2','REF',note='PER-COUNTY LEAD v2: REF + per-county-lead features')
d.to_parquet(LAB/'table_v3.parquet',index=False)
