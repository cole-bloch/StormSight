"""GEFS gust maps around every county, for the storm transformer's small CNN (storm_transformer.py --variant attn+map).
A 16 x 16 window of 0.25-degree cells (about 400 km) centred on the county, 5 channels: strongest gust, hours over
15 and 20 m/s, mean gust, hour of the strongest gust. Storms without GEFS get zeros.
    .venv/bin/python cnn/overnight_scripts/gefs_maps.py   -> data/processed/cnn/transformer_ge_map/"""
import sys, shutil; sys.path.insert(0,'cnn'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, outage_pipeline as op
import gefs_features as GF
CNN=op.PROC/'cnn'; src,out=CNN/'transformer_ge',CNN/'transformer_ge_map'; out.mkdir(exist_ok=True)
t=pd.read_parquet(src/'table.parquet'); shutil.copy(src/'table.parquet',out/'table.parquet'); shutil.copy(src/'feats.txt',out/'feats.txt')
issued=pd.read_parquet(CNN/'forecast_storm_county.parquet').groupby('storm_id').fc_advisory_issued.first()
W=16; maps=np.zeros((len(t),5,W,W),np.float16); n=0
for sid,rows in t.groupby('storm_id').indices.items():
    ts=issued.get(sid)
    if ts is None or pd.isna(ts): continue
    m=GF.run_maps(GF.init_for((pd.Timestamp(ts)-pd.Timedelta(hours=3)).floor('6h')))
    if m is None: continue
    gust,hours,la,lo=m
    st=np.stack([gust.max(0)/40,3*(gust>=15).sum(0)/60,3*(gust>=20).sum(0)/40,gust.mean(0)/20,hours[gust.argmax(0)]/120])
    st=np.pad(st,((0,0),(W,W),(W,W)),mode='edge')
    i=np.abs(la[:,None]-t.lat.values[rows][None]).argmin(0); j=np.abs(lo[:,None]-np.mod(t.lon.values[rows],360)[None]).argmin(0)
    for k,r in enumerate(rows): maps[r]=st[:,i[k]+W-W//2:i[k]+W+W//2,j[k]+W-W//2:j[k]+W+W//2]
    n+=1
np.save(out/'maps.npy',np.clip(maps,0,2)); print(n,'storms with maps',maps.shape)
