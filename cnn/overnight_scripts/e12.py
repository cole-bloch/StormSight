import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T
from history2_features import H2
h2=pd.read_parquet(CNN/'history2_storm_county.parquet')
def run(d,Z,S,tag,note,ref='REF',cols=('RCT-MC',)):
    res=pd.concat(Parallel(n_jobs=4)(delayed(R.fold)(d,Z,S,h) for h in sorted(d.storm_id.unique())),ignore_index=True)
    for c in cols:
        nm=f'{tag}:{c}'; save(res.rename(columns={c:'pred'}),nm); score(nm,nm,ref,note=f'{note}: {c}')
    return res
d,FH=base(); d=d.merge(h2,on=KEY,how='left')
al={'rc_dist_km':'fc_dist_km','rc_signed_dist_km':'fc_signed_dist_km','rc_speed_kmh':'fc_speed_kmh','rc_vmax_near_kt':'fc_vmax_near_kt','rc_track_vmax_kt':'fc_track_vmax_kt',
    'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
for a,b in al.items(): d[a]=d[b]
Zs=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']+H2
P=['rc_p34','rc_p50','rc_p64']
Ss={sid:s['mc'] for sid,s in T.build(d,1.0,200,1).items() if s['mc'] is not None}
run(d,[c for c in Zs if c not in P],Ss,'S+H2-noP','report protocol, true-track model WITHOUT NHC wind probabilities',ref='S+H2:RCT-MC')
# replace NHC probabilities by Monte Carlo ones from the same simulated tracks (train: from each storm's own forecast samples)
for sid,g in d.groupby('storm_id'):
    if sid in Ss:
        w=Ss[sid][...,3]*np.minimum(1,(40/np.maximum(Ss[sid][...,0],1))**0.6)
        for kt in (34,50,64): d.loc[g.index,f'mcp{kt}']=(w>=kt).mean(0)*100
run(d,Zs+['mcp34','mcp50','mcp64'],Ss,'S+H2+mcP','report protocol + Monte Carlo wind chances as extra context',ref='S+H2:RCT-MC')
# different random numbers for the simulated tracks, to see how stable the headline is
np.random.seed(1)
import mc_tracks
orig=np.random.default_rng
Ss2={}
rng=np.random.default_rng(12345); tr=mc_tracks.chosen_advisories(d)
for sid,g in d.groupby('storm_id'):
    if sid in tr:
        a=tr[sid]; Pxy=g[['cx','cy']].to_numpy()
        Ss2[sid]=np.stack([mc_tracks.geometry(Pxy,*mc_tracks.perturb(a['F'],a['vmax'],a['tau'],rng,1.0),a['T']) for _ in range(200)])
run(d,Zs,Ss2,'S+H2-seedB','report protocol, new random simulated tracks',ref='S+H2:RCT-MC')
