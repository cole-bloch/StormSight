import sys; sys.path.insert(0,'cnn')
from lab import *
score('TFT-MC_storm','TFT-MC_storm','REF',note='report protocol: storm transformer trained on the true track, averaged over 50 simulated tracks')
score('TFT-PLUG_storm','TFT-PLUG_storm','REF',note='same network, single forecast')
score('TFT-MC_storm','TFT-MC_storm vs TF','TF',record=False)
for n,ns in {'G4_REF+TFT-MC':['REF','TFT-MC_storm'],'G4_TRUTHMC+TFT-MC':['S:RCT-MC','TFT-MC_storm'],'G4_REF+TF+TRUTHMC+TFT-MC':['REF','TF','S:RCT-MC','TFT-MC_storm'],'G4_S+H2MC+TFT-MC':['S+H2:RCT-MC','TFT-MC_storm']}.items():
    blend(ns,n); score(n,n,'REF',note='report protocol blend: '+' + '.join(ns))
