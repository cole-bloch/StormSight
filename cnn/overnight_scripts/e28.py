"""Intensity guidance spread: do the hurricane-intensity models available with the advisory (early/interpolated
guidance in the NHC a-deck at the advisory's synoptic time) say the storm could be stronger than the official forecast?"""
import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R, mc_tracks as T
from radii_features import ofcl
from gefs_features import GE
from history2_features import H2
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base()
issued=pd.read_parquet(CNN/'forecast_storm_county.parquet').groupby('storm_id').fc_advisory_issued.first()
TECH=['IVCN','ICON','HCCA','DSHP','LGEM','SHIP','HWFI','HMNI','HFAI','HFBI','AVNI','EGRI','CTCI','NVGI','EMXI']
rows=[]
for sid in sorted(d.storm_id.unique()):
    t=issued.get(sid)
    if t is None or pd.isna(t): continue
    c0=(pd.Timestamp(t)-pd.Timedelta(hours=3)).floor('6h'); pk=[]
    for tech in TECH:
        try: a=ofcl(sid,tech)
        except Exception: continue
        if len(a)==0: continue
        a=a[(a.cycle==c0)&(a.tau<=72)]
        if len(a)>=3 and a.vmax.notna().any(): pk.append(a.vmax.max())
    o=ofcl(sid); o1=o[(o.cycle==o.cycle[o.cycle<=c0].max())&(o.tau<=72)] if (o.cycle<=c0).any() else o.iloc[:0]
    o0=o[(o.cycle==o.cycle[o.cycle<=c0-pd.Timedelta(hours=24)].max())&(o.tau<=96)] if (o.cycle<=c0-pd.Timedelta(hours=24)).any() else o.iloc[:0]
    op_=o1.vmax.max() if len(o1) else np.nan
    rows.append({'storm_id':sid,'gd_n':len(pk),'gd_max':max(pk) if pk else np.nan,'gd_med':np.median(pk) if pk else np.nan,'gd_sd':np.std(pk) if len(pk)>1 else np.nan,
                 'gd_max_minus_ofcl':(max(pk)-op_) if pk else np.nan,'ofcl_trend24':op_-o0.vmax.max() if len(o0) else np.nan})
g=pd.DataFrame(rows); print(g.describe().T.round(1).to_string())
d=d.merge(g,on='storm_id',how='left'); GD=['gd_max','gd_med','gd_sd','gd_max_minus_ofcl','ofcl_trend24']
loso(d,FH+GE+H2+GD,'Z1_S+guidance',n_jobs=6); score('Z1_S+guidance','Z1_S+guidance','Q2_S+GE+H2',note='report protocol: + intensity guidance spread and 24 h trend of the official intensity forecast')
