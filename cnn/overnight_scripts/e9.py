import sys; sys.path.insert(0,'cnn')
from lab import *
save(pd.read_parquet(CNN/'transformer_rc/pred_attn.parquet'),'TF_rc')
score('TF_rc','TF_rc','REF',note='PER-COUNTY LEAD: storm transformer retrained on per-county-lead features')
score('TF_rc','TF_rc vs RC','RCb',note='same, compared with RC XGBoost',record=False)
for n,ns in {'G2_RC+TF_rc':['RCb','TF_rc'],'G2_RCT-MC+TF_rc':['RCT-MC_s1.0','TF_rc'],'G2_RC+RCT-MC+TF_rc':['RCb','RCT-MC_s1.0','TF_rc']}.items():
    blend(ns,n); score(n,n,'REF',note='PER-COUNTY LEAD blend: '+' + '.join(ns))
score('G2_RC+RCT-MC+TF_rc','3way vs RCT-MC','RCT-MC_s1.0',record=False)
# report protocol blends with the emulator
for n,ns in {'G3_REF+TF+TRUTHMC+EMU':['REF','TF','TRUTHMC','EMU-MC-nonoise'],'G3_REF+TF+EMU':['REF','TF','EMU-MC-nonoise']}.items():
    blend(ns,n); score(n,n,'REF',note='report protocol blend: '+' + '.join(ns))
score('G3_REF+TF+TRUTHMC+EMU','4way vs BLEND3','BLEND3',record=False)
