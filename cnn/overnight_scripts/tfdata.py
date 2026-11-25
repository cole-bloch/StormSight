import sys; sys.path.insert(0,'cnn')
from lab import *
d=pd.read_parquet(LAB/'table_v3.parquet'); _,FH=base()
RCx=['rc_dist_km','rc_signed_dist_km','rc_speed_kmh','rc_vmax_near_kt','rc_track_vmax_kt','rc_vmax_now_kt','rc_pmin_now_mb','rc_lead_h','rc_notice_h','rc_p34','rc_p50','rc_p64','rc_distfull_km','rc_signedfull_km','rc_vfull_kt']
RC=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+RCx
t=pd.read_parquet(CNN/'transformer/table.parquet')[KEY+['lat','lon','target']]
o=d[KEY+['y']+RC].merge(t,on=KEY); o['fc_p34']=o.rc_p34     # only used to centre the position features
out=CNN/'transformer_rc'; out.mkdir(exist_ok=True)
o.to_parquet(out/'table.parquet',index=False); (out/'feats.txt').write_text('\n'.join(RC)); print(o.shape)
