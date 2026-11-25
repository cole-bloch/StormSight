import sys; sys.path.insert(0,'cnn')
from lab import *
import gefs_features as GF
from gefs_features import GE
from history2_features import H2
from evaluate import HRRRFC_FEATS
from radii_features import county_latlon
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base()
issued=pd.read_parquet(CNN/'forecast_storm_county.parquet').groupby('storm_id').fc_advisory_issued.first()
G2=['ge2_max25','ge2_mean','ge2_p90','ge2_h10','ge2_first15','ge2_grad']; GP=['gep_gust_max','gep_gust_max9','gep_h15','gep_h20','gep_d_gust','gep_d_h15']
d[G2+GP]=np.nan
for sid,g in d.groupby('storm_id'):
    t=issued.get(sid)
    if t is None or pd.isna(t): continue
    init=GF.init_for((pd.Timestamp(t)-pd.Timedelta(hours=3)).floor('6h')); m=GF.run_maps(init)
    if m is None: continue
    gust,hours,la,lo=m; clat,clon=county_latlon(g.fips.values)
    i=np.clip(np.abs(la[:,None]-clat[None]).argmin(0),2,len(la)-3); j=np.clip(np.abs(lo[:,None]-np.mod(clon,360)[None]).argmin(0),2,len(lo)-3)
    v=gust[:,i,j]; m25=np.max([gust[:,i+a,j+b] for a in range(-2,3) for b in range(-2,3)],0).max(0)
    first=np.where((v>=15).any(0),hours[(v>=15).argmax(0)],200.0)
    d.loc[g.index,G2]=np.c_[m25,v.mean(0),np.percentile(v,90,0),3*(v>=10).sum(0),first,m25-v.max(0)]
    mp=GF.run_maps(init-pd.Timedelta(hours=24))                         # the run of the day before: has the forecast been steady?
    if mp is not None:
        f0,f1=GF.county_features(m,clat,clon),GF.county_features(mp,clat,clon)
        d.loc[g.index,GP]=np.c_[f1[:,0],f1[:,1],f1[:,2],f1[:,3],f0[:,0]-f1[:,0],f0[:,2]-f1[:,2]]
print('coverage: richer %.2f, previous-day run %.2f, HRRR forecast %.2f'%(d.ge2_max25.notna().mean(),d.gep_gust_max.notna().mean(),d[HRRRFC_FEATS[0]].notna().mean()))
B=FH+GE+H2; ref='Q2_S+GE+H2'
for nm,f in (('W1_S+ge2',G2),('W1_S+prevrun',GP),('W1_S+hrrrfc',HRRRFC_FEATS),('W1_S+ge2+prevrun',G2+GP)):
    loso(d,B+f,nm,n_jobs=8); score(nm,nm,ref,note=f'report protocol: REF+GEFS+H2 + {nm[5:]} features')
d.to_parquet(LAB/'table_storm_final3.parquet',index=False)
