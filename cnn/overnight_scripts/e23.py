import sys, time; sys.path.insert(0,'cnn')
from lab import *
need=[CNN/'transformer_ge/pred_attn.parquet',CNN/'transformer_rc_ge/pred_attn.parquet',LAB/'pred_TFT-MC_storm+X.parquet',LAB/'pred_TFT-MC_county+X.parquet']
while not all(p.exists() for p in need): time.sleep(30)
time.sleep(5)
save(pd.read_parquet(need[0]),'TF_ge'); save(pd.read_parquet(need[1]),'TF_rc_ge')
print('--- report protocol')
score('TF_ge','TF_ge','REF',note='report protocol: storm transformer with GEFS + sharper history')
score('TFT-MC_storm+X','TFT-MC_storm+X','REF',note='report protocol: true-track Monte Carlo transformer with GEFS + sharper history')
score('TFT-PLUG_storm+X','TFT-PLUG_storm+X','REF',note='same network, single forecast')
X='S+GE+H2:RCT-MC'
for n,ns in {'FINAL_S_xgb+tf':[X,'TF_ge'],'FINAL_S_xgb+tft':[X,'TFT-MC_storm+X'],'FINAL_S_3way':[X,'TF_ge','TFT-MC_storm+X'],'FINAL_S_4way':[X,'Q2_S+GE+H2','TF_ge','TFT-MC_storm+X']}.items():
    blend(ns,n); score(n,n,'REF',note='report protocol FINAL blend: '+' + '.join(ns))
score('FINAL_S_3way','FINAL_S_3way vs xgb',X,record=False); score('FINAL_S_3way','FINAL_S_3way vs BLEND3','BLEND3',record=False); score('FINAL_S_3way','FINAL_S_3way vs REF+TF','REF+TF',record=False)
print('--- per-county protocol')
score('TF_rc_ge','TF_rc_ge','REF',note='PER-COUNTY LEAD: storm transformer with GEFS + sharper history')
score('TFT-MC_county+X','TFT-MC_county+X','REF',note='PER-COUNTY LEAD: true-track Monte Carlo transformer with GEFS + sharper history')
X='C+GE+H2:RCT-MC'
for n,ns in {'FINAL_C_xgb+tf':[X,'TF_rc_ge'],'FINAL_C_xgb+tft':[X,'TFT-MC_county+X'],'FINAL_C_3way':[X,'TF_rc_ge','TFT-MC_county+X'],'FINAL_C_4way':[X,'Q1_C+GE+H2','TF_rc_ge','TFT-MC_county+X']}.items():
    blend(ns,n); score(n,n,'REF',note='PER-COUNTY LEAD FINAL blend: '+' + '.join(ns))
score('FINAL_C_3way','FINAL_C_3way vs xgb',X,record=False)
