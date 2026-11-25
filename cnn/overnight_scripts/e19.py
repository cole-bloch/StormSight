import sys, time; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R
from gefs_features import GE, GE_ENS, GE_RAIN
from history2_features import H2
while not (CNN/'gefs_rolling_extra_storm_county.parquet').exists(): time.sleep(30)
time.sleep(3)
d=pd.read_parquet(LAB/'table_storm_final.parquet').merge(pd.read_parquet(CNN/'gefs_extra_storm_county.parquet'),on=KEY,how='left'); _,FH=base()
print('coverage storm: ens %.2f rain %.2f'%(d.ge_ens_max.notna().mean(),d.ge_rain_total.notna().mean()))
B=FH+GE+H2; ref='Q2_S+GE+H2'
for nm,f in (('U1_S+ens',GE_ENS),('U1_S+rain',GE_RAIN),('U1_S+ens+rain',GE_ENS+GE_RAIN)):
    loso(d,B+f,nm,n_jobs=3); score(nm,nm,ref,note=f'report protocol: REF+GEFS+H2 + {f}')
d.to_parquet(LAB/'table_storm_final2.parquet',index=False)
c=pd.read_parquet(LAB/'table_county_final.parquet').merge(pd.read_parquet(CNN/'gefs_rolling_extra_storm_county.parquet'),on=KEY,how='left'); _,Z=R.table(); RC=Z+R.G_RC
B=RC+GE+H2; ref='Q1_C+GE+H2'
for nm,f in (('U1_C+ens',GE_ENS),('U1_C+rain',GE_RAIN),('U1_C+ens+rain',GE_ENS+GE_RAIN)):
    loso(c,B+f,nm,n_jobs=3); score(nm,nm,ref,note=f'PER-COUNTY LEAD: RC+GEFS+H2 + {f}')
c.to_parquet(LAB/'table_county_final2.parquet',index=False)
