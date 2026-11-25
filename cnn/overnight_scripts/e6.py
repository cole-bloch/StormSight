import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as M
d,Z=M.table(); RC=Z+M.G_RC
# actual notice achieved by the per-county rule
act=(d.time_near-d.rc_issued).dt.total_seconds()/3600
print('ACTUAL hours between chosen advisory and real closest approach: median %.0f, 10th pct %.0f, share <24h %.3f, share <12h %.3f'%(act.median(),act.quantile(.1),(act<24).mean(),(act<12).mean()))
fc=pd.read_parquet(CNN/'forecast_storm_county.parquet')[KEY+['fc_advisory_issued']]; a0=(d.time_near-d.merge(fc,on=KEY).fc_advisory_issued).dt.total_seconds()/3600
print('same for the storm-level advisory: median %.0f, 10th pct %.0f, share <24h %.3f'%(a0.median(),a0.quantile(.1),(a0<24).mean()))
TR=[]
for L in (48,72):
    r=pd.read_parquet(CNN/f'rolling_storm_county_L{L}.parquet')
    keep=['rc_dist_km','rc_vmax_near_kt','rc_p34','rc_p50','rc_p64','rc_distfull_km','rc_signed_dist_km']
    r=r[KEY+keep].rename(columns={c:f'{c}_L{L}' for c in keep}); d=d.merge(r,on=KEY,how='left')
    for c in keep:
        d[f't{L}_{c}']=d[c]-d[f'{c}_L{L}'].fillna(0) if 'rc_p' in c else d[c]-d[f'{c}_L{L}']; TR.append(f't{L}_{c}')
loso(d,RC+TR,'F1_rc_trend'); score('F1_rc_trend','F1_rc_trend','RCb',note='PER-COUNTY LEAD: RC + change since the advisories with 48 h and 72 h notice')
L48=[c for c in d.columns if c.endswith('_L48')]
loso(d,RC+L48,'F1_rc+L48'); score('F1_rc+L48','F1_rc+L48','RCb',note='PER-COUNTY LEAD: RC + the 48 h-notice advisory features')
for n,ns in {'G1_RC-MC+RCT-MC':['RC-MC_s1.0','RCT-MC_s1.0'],'G1_RC+RCT-MC':['RC_s1.0','RCT-MC_s1.0'],'G1_RCT-PLUG+RCT-MC':['RCT-PLUG_s1.0','RCT-MC_s1.0']}.items():
    blend(ns,n); score(n,n,'REF',note='PER-COUNTY LEAD blend: '+' + '.join(ns))
