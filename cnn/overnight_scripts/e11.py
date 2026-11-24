import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T
from history2_features import H2
h2=pd.read_parquet(CNN/'history2_storm_county.parquet')
def run(d,Z,S,tag,note,ref='REF'):
    res=pd.concat(Parallel(n_jobs=5)(delayed(R.fold)(d,Z,S,h) for h in sorted(d.storm_id.unique())),ignore_index=True)
    for c in ('RC','RCT-PLUG','RCT-MC'):
        nm=f'{tag}:{c}'; save(res.rename(columns={c:'pred'}),nm); score(nm,nm,ref,note=f'{note}: {c}')
# report protocol through the same code: alias the storm-level forecast columns
d,FH=base(); d=d.merge(h2,on=KEY,how='left')
al={'rc_dist_km':'fc_dist_km','rc_signed_dist_km':'fc_signed_dist_km','rc_speed_kmh':'fc_speed_kmh','rc_vmax_near_kt':'fc_vmax_near_kt','rc_track_vmax_kt':'fc_track_vmax_kt',
    'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
for a,b in al.items(): d[a]=d[b]
Zs=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']
Ss={sid:s['mc'] for sid,s in T.build(d,1.0,200,1).items() if s['mc'] is not None}
run(d,Zs,Ss,'S','report protocol, unified code')
run(d,Zs+H2,Ss,'S+H2','report protocol + sharper history')
dc,Zc=R.table(); dc=dc.merge(h2,on=KEY,how='left'); Sc=R.samples(dc,1.0,200)
run(dc,Zc+H2,Sc,'C+H2','PER-COUNTY LEAD + sharper history')
score('C+H2:RCT-MC','C+H2:RCT-MC vs RCT-MC','RCT-MC_s1.0',record=False); score('S+H2:RCT-MC','S+H2 vs S','S:RCT-MC',record=False)
