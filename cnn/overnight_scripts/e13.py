import sys; sys.path.insert(0,'cnn')
from lab import *
from history2_features import H2
d,FH=base(); d=d.merge(pd.read_parquet(CNN/'history2_storm_county.parquet'),on=KEY,how='left')
fcc=[c for c in FC_ALL]
def at(L):
    f=pd.read_parquet(CNN/f'forecast_storm_county_L{L}.parquet').drop(columns=['fc_advisory_issued'])
    x=d.drop(columns=fcc).merge(f,on=KEY,how='left'); x[FC_NHC]=x[FC_NHC].fillna(0); return x
L={l:at(l) for l in (72,48,24,12)}
print({l:round(float(x.fc_lead_h.median()),1) for l,x in L.items()})
for nm,ls in {'M1_leads_all':(72,48,24,12),'M1_leads_early':(72,48),'M1_leads_late':(24,12),'M1_leads_48_24':(48,24)}.items():
    ex=pd.concat([L[l] for l in ls],ignore_index=True)
    loso(d,FH,nm,extra_train=ex,n_jobs=4); score(nm,nm,'REF',note=f'REF trained on the 36 h advisory plus the {ls} h advisories of the training storms (real forecast errors as augmentation)')
ex=pd.concat([L[l] for l in (72,48,24,12)],ignore_index=True)
loso(d,FH+H2,'M1_leads_all+H2',extra_train=ex,n_jobs=4); score('M1_leads_all+H2','M1_leads_all+H2','REF',note='same with sharper history')
# plus truth rows (best track as a "lead 0" forecast)
t=d.copy(); t['fc_dist_km'],t['fc_signed_dist_km'],t['fc_speed_kmh'],t['fc_vmax_near_kt'],t['fc_track_vmax_kt']=t.dist_km,t.signed_dist_km,t.speed_kmh,t.vmax_kt_near,t.track_vmax_kt; t['fc_lead_h']=0.0
loso(d,FH,'M1_leads_all+truth',extra_train=pd.concat([ex,t],ignore_index=True),n_jobs=4); score('M1_leads_all+truth','M1_leads_all+truth','REF',note='also with best-track rows as lead 0')
