import sys; sys.path.insert(0,'cnn')
from lab import *
import mc_rolling as R
from gefs_features import GE
from history2_features import H2
from evaluate import HRRR_FEATS
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base()
al={'rc_vmax_now_kt':'fc_vmax_now_kt','rc_pmin_now_mb':'fc_pmin_now_mb','rc_lead_h':'fc_lead_h','rc_p34':'fc_p34','rc_p50':'fc_p50','rc_p64':'fc_p64'}
for x,y in al.items(): d[x]=d[y]
Z=[c for c in FH if not c.startswith('fc_') or c=='fc_soil_moisture']+[c for c in R.CTX if c!='rc_notice_h']+GE+H2
loso(d,Z+R.G_BT,'ORACLE_track+GE+H2',n_jobs=6); score('ORACLE_track+GE+H2','ORACLE_track+GE+H2','S+GE+H2:RCT-MC',note='NOT HONEST: the new XGBoost model given the real track at prediction time')
loso(d,Z+R.G_BT+HRRR_FEATS,'ORACLE_weather+GE+H2',n_jobs=6); score('ORACLE_weather+GE+H2','ORACLE_weather+GE+H2','S+GE+H2:RCT-MC',note='NOT HONEST: real track and real HRRR weather at prediction time')
