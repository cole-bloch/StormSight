import sys; sys.path.insert(0,'cnn'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, outage_pipeline as op
from radii_features import ofcl
from ensemble_features import hav_km
from mc_tracks import TAU, TRACK_ERR_NM, INT_ERR_KT
h,_=op.parse_hurdat2(sorted((op.RAW/'hurdat2').glob('hurdat2-*.txt'))[-1])
d=pd.read_parquet(op.PROC/'modeling_table.parquet'); rows=[]
for sid in sorted(d.storm_id.unique()):
    try: a=ofcl(sid)
    except Exception: continue
    b=h[h.storm_id==sid].drop_duplicates('time').sort_values('time')
    if a.empty or len(b)<2: continue
    a=a[a.tau.isin([0,12,24,36,48,60,72,96,120])].copy(); a['valid']=a.cycle+pd.to_timedelta(a.tau,'h')
    a=a[(a.valid>=b.time.min())&(a.valid<=b.time.max())]
    x=(b.time-b.time.min()).dt.total_seconds().to_numpy(); xi=(a.valid-b.time.min()).dt.total_seconds().to_numpy()
    a['te']=hav_km(a.lat.to_numpy(),a.lon.to_numpy(),np.interp(xi,x,b.lat),np.interp(xi,x,b.lon))/1.852
    a['ie']=np.abs(a.vmax-np.interp(xi,x,b.vmax_kt)); a['sid']=sid; rows.append(a[['sid','tau','te','ie']])
e=pd.concat(rows)
t=e.groupby('tau').agg(n=('te','size'),track_nm=('te','mean'),int_kt=('ie','mean'))
t['storm_mean_track']=e.groupby(['sid','tau']).te.mean().groupby('tau').mean(); t['storm_mean_int']=e.groupby(['sid','tau']).ie.mean().groupby('tau').mean()
t['my_track']=np.interp(t.index,TAU,TRACK_ERR_NM); t['my_int']=np.interp(t.index,TAU,INT_ERR_KT)
t['ratio_track']=t.track_nm/t.my_track; t['ratio_int']=t.int_kt/t.my_int
print(t.round(2).to_string()); t.to_csv(op.PROC/'cnn/lab/ofcl_errors_46storms.csv')
