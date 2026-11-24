import sys; sys.path.insert(0,'cnn')
from lab import *
from pyproj import Transformer
d,FH=base()
# A1: earlier advisories (48 h and 72 h before landfall) and how the forecast changed since
for L in (48,72):
    f=pd.read_parquet(CNN/f'forecast_storm_county_L{L}.parquet').drop(columns=['fc_advisory_issued'])
    f=f.rename(columns={c:c+f'_L{L}' for c in f.columns if c not in KEY}); d=d.merge(f,on=KEY,how='left')
TR=[]
for L in (48,72):
    for c in ('fc_dist_km','fc_vmax_near_kt','fc_p50','fc_p34','fc_track_vmax_kt','fc_signed_dist_km'):
        d[f'd{L}_{c}']=d[c]-d[f'{c}_L{L}']; TR.append(f'd{L}_{c}')
L48=[c for c in d.columns if c.endswith('_L48') and 'soil' not in c and 'lead' not in c]
loso(d,FH+TR,'A1_trend'); score('A1_trend','A1_trend','REF',note='REF + change in forecast since the 48 h and 72 h advisories')
loso(d,FH+TR+L48,'A1_trend+L48'); score('A1_trend+L48','A1_trend+L48','REF',note='REF + trends + the 48 h advisory features themselves')
# A2: season and location
lon,lat=Transformer.from_crs(op.CRS_M,4326,always_xy=True).transform(d.cx.values,d.cy.values)
d['lat'],d['lon']=lat,lon; d['doy']=pd.to_datetime(d.landfall_time).dt.dayofyear; d['yr']=d.year
loso(d,FH+['doy'],'A2_doy'); score('A2_doy','A2_doy','REF',note='REF + day of year')
loso(d,FH+['lat','lon'],'A2_latlon'); score('A2_latlon','A2_latlon','REF',note='REF + county latitude/longitude')
loso(d,FH+['yr'],'A2_year'); score('A2_year','A2_year','REF',note='REF + year (EAGLE-I coverage drifts)')
# A4: train directly on the yes/no question
for t in ('cls20','cls50','cls05','raw'):
    loso(d,FH,f'A4_{t}',target=t); score(f'A4_{t}',f'A4_{t}','REF',note=f'same inputs, target {t}')
p=blend(['A4_cls05','A4_cls20','A4_cls50'],'A4_ordinal'); score('A4_ordinal','A4_ordinal','REF',note='mean of P(>5%),P(>20%),P(>50%)')
# A8: seeds and hyperparameters
loso(d,FH,'A8_seeds5',seeds=range(5)); score('A8_seeds5','A8_seeds5','REF',note='REF averaged over 5 seeds')
for nm,p in {'d3':dict(max_depth=3),'d6':dict(max_depth=6),'slow':dict(n_estimators=800,learning_rate=0.02),'mcw20':dict(min_child_weight=20),
             'cs5':dict(colsample_bytree=0.5),'d6mcw20cs5':dict(max_depth=6,min_child_weight=20,colsample_bytree=0.5,n_estimators=500,learning_rate=0.03)}.items():
    loso(d,FH,f'A8_{nm}',params=p); score(f'A8_{nm}',f'A8_{nm}','REF',note=f'REF with {p}')
# A7: extra storms as training-only rows
import expand_storms as es
a,_=es.load_all(); x=a[a.extra_storm]
print('extra rows',len(x),'storms',x.storm_id.nunique())
loso(d,FH,'A7_extra',extra_train=x); score('A7_extra','A7_extra','REF',note='REF trained with 10 extra non-landfall storms')
