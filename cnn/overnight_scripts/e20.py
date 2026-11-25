import sys; sys.path.insert(0,'cnn')
from lab import *
score('TFT-MC_county','TFT-MC_county','REF',note='PER-COUNTY LEAD: transformer trained on true track, averaged over simulated tracks')
score('TFT-MC_county','TFT-MC_county vs TF_rc','TF_rc',record=False)
for n,ns in {'G5_RCT-MC+TFT-MC_c':['RCT-MC_s1.0','TFT-MC_county'],'G5_C+H2MC+TFT-MC_c':['C+H2:RCT-MC','TFT-MC_county']}.items():
    blend(ns,n); score(n,n,'REF',note='PER-COUNTY LEAD blend: '+' + '.join(ns))
