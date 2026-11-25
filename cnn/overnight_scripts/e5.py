import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as M
from scipy.spatial import cKDTree
d,Z=M.table(); RC=Z+M.G_RC
loso(d,RC,'RCb'); score('RCb','RCb','REF',note='PER-COUNTY LEAD base: context + 5 rc track inputs (same as RC)')
R='RCb'
# E1 neighbours within 75 km in the same storm
NB=[]
src=['rc_p50','rc_p34','rc_vmax_near_kt','h_mean','rc_dist_km']
for c in src: d[f'nb_mean_{c}']=np.nan; d[f'nb_max_{c}']=np.nan; NB+= [f'nb_mean_{c}',f'nb_max_{c}']
for sid,g in d.groupby('storm_id'):
    P=g[['cx','cy']].to_numpy(); nb=cKDTree(P).query_ball_point(P,75000)
    for c in src:
        v=g[c].to_numpy()
        d.loc[g.index,f'nb_mean_{c}']=[np.nanmean(v[i]) if len(i) else np.nan for i in nb]
        d.loc[g.index,f'nb_max_{c}']=[np.nanmax(v[i]) if len(i) else np.nan for i in nb]
import warnings; warnings.filterwarnings('ignore')
loso(d,RC+NB,'E1_neighbours'); score('E1_neighbours','E1_neighbours',R,note='RC + mean/max of forecast and history over counties within 75 km')
# storm-level summaries (what the transformer could see): size of threat
d['st_n']=d.groupby('storm_id').fips.transform('size'); d['st_p50_share']=d.groupby('storm_id').rc_p50.transform(lambda x:(x>=10).mean()); d['st_p34_mean']=d.groupby('storm_id').rc_p34.transform('mean')
d['st_rank_p50']=d.groupby('storm_id').rc_p50.rank(pct=True); d['st_rank_dist']=d.groupby('storm_id').rc_dist_km.rank(pct=True)
ST=['st_n','st_p50_share','st_p34_mean','st_rank_p50','st_rank_dist']
loso(d,RC+ST,'E1_stormlevel'); score('E1_stormlevel','E1_stormlevel',R,note='RC + storm-level threat size and within-storm ranks')
# E2 weights
d['w_sqrt']=np.sqrt(d.customers/d.customers.median()).clip(0.2,5); d['w_log']=d.log_customers/d.log_customers.mean()
loso(d,RC,'E2_wsqrt',weight_col='w_sqrt'); score('E2_wsqrt','E2_wsqrt',R,note='RC, training weight sqrt(customers): big counties have cleaner labels')
# E3 robust losses
loso(d,RC,'E3_huber',params=dict(objective='reg:pseudohubererror')); score('E3_huber','E3_huber',R,note='RC, pseudo-Huber loss on the log target')
loso(d,RC,'E3_mae',params=dict(objective='reg:absoluteerror')); score('E3_mae','E3_mae',R,note='RC, absolute-error loss on the log target')
# E6 monotone constraints
mono={c:1 for c in ['rc_p34','rc_p50','rc_p64','h_mean','h_days_1','h_days_5','h_p99','h_max','h_days_01']}
loso(d,RC,'E6_mono',params=dict(monotone_constraints=mono)); score('E6_mono','E6_mono',R,note='RC, outage forced to rise with wind chances and outage history')
# E7 compact feature set
imp=['log_customers','log_pop_density','coast_km','log_max_utility_customers','saidi_nomed','saifi_nomed','elev_mean_m','pct_mobile_homes','log_housing_density','tx_km_per_100km2']
from history_features import HIST
C=imp+HIST+M.CTX+M.G_RC+['fc_soil_moisture']
loso(d,C,'E7_compact'); score('E7_compact','E7_compact',R,note='RC with only 10 county inputs instead of 21')
# E4 oracle: is there value in best-track wind radii?
ZB=Z+M.G_BT; RAD=['r34_max_near','r50_max_near','r64_max_near','in_r34','in_r50','in_r64']
loso(d,ZB,'E4_oracle_bt'); score('E4_oracle_bt','E4_oracle_bt',R,note='NOT HONEST (oracle): real track geometry at test time')
loso(d,ZB+RAD,'E4_oracle_bt+radii'); score('E4_oracle_bt+radii','E4_oracle_bt+radii','E4_oracle_bt',note='NOT HONEST (oracle): + real wind radii')
d.to_parquet(LAB/'table_v5.parquet',index=False)
