import sys; sys.path.insert(0,'cnn')
from lab import *
from history2_features import H2
d,FH=base(); d=d.merge(pd.read_parquet(CNN/'history2_storm_county.parquet'),on=KEY,how='left')
loso(d,FH+H2,'K1_hist2',n_jobs=6); score('K1_hist2','K1_hist2','REF',note='REF + sharper outage history (event days, restoration, windows, coverage)')
for c in H2:
    p=loso(d,FH+[c],n_jobs=6); score(p,f'K1_+{c}','REF',note=f'REF + {c} only')
noh=[c for c in FH if c not in HIST]
loso(d,noh+H2,'K1_hist2_only',n_jobs=6); score('K1_hist2_only','K1_hist2_only','REF',note='F + new history only (old history removed)')
