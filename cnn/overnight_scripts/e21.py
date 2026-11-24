import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T, gefs_features as GF
from gefs_features import GE
from history2_features import H2
from radii_features import county_latlon
h2=pd.read_parquet(CNN/'history2_storm_county.parquet')
d0,FH=base(); d0=d0.merge(h2,on=KEY,how='left')
al={'rc_dist_km':'fc_dist_km','rc_signed_dist_km':'fc_signed_dist_km','rc_speed_kmh':'fc_speed_kmh','rc_vmax_near_kt':'fc_vmax_near_kt','rc_track_vmax_kt':'fc_track_vmax_kt',
    'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
Zs=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']
for L in (72,48,24,12):
    tag=f'_L{L}'
    f=pd.read_parquet(CNN/f'forecast_storm_county{tag}.parquet')
    issued=f.groupby('storm_id').fc_advisory_issued.first(); f=f.drop(columns=['fc_advisory_issued'])
    d=d0.drop(columns=list(FC_ALL)).merge(f,on=KEY,how='left'); d[FC_NHC]=d[FC_NHC].fillna(0)
    for a,b in al.items(): d[a]=d[b]
    d[GE]=np.nan
    for sid,g in d.groupby('storm_id'):
        t=issued.get(sid)
        if t is None or pd.isna(t): continue
        m=GF.run_maps(GF.init_for((pd.Timestamp(t)-pd.Timedelta(hours=3)).floor('6h')))
        if m is not None: d.loc[g.index,GE]=GF.county_features(m,*county_latlon(g.fips.values))
    print(L,'h: storms with GEFS',d[d.ge_gust_max.notna()].storm_id.nunique(),flush=True)
    p=loso(d,FH+GE+H2,f'S+GE+H2{tag}',n_jobs=3); score(p,f'S+GE+H2{tag}',f'REF{tag}',note=f'report protocol at {L} h lead: REF + GEFS + sharper history')
    tr=T.chosen_advisories(d,tag); rng=np.random.default_rng(0); S={}
    for sid,g in d.groupby('storm_id'):
        if sid in tr:
            a=tr[sid]; P=g[['cx','cy']].to_numpy()
            S[sid]=np.stack([T.geometry(P,*T.perturb(a['F'],a['vmax'],a['tau'],rng,1.0),a['T']) for _ in range(200)])
    res=pd.concat(Parallel(n_jobs=3)(delayed(R.fold)(d,Zs+GE+H2,S,h) for h in sorted(d.storm_id.unique())),ignore_index=True)
    n=f'S+GE+H2{tag}:RCT-MC'; save(res.rename(columns={'RCT-MC':'pred'}),n); score(n,n,f'REF{tag}',note=f'report protocol at {L} h lead: Monte Carlo + GEFS + sharper history')
