import sys; sys.path.insert(0,'cnn')
from lab import *
from gefs_features import GE
from history2_features import H2
t=pd.read_parquet(CNN/'transformer/table.parquet')[KEY+['lat','lon','target']]
s=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base(); f=FH+H2+GE
o=s[KEY+['y']+f].merge(t,on=KEY); out=CNN/'transformer_ge'; out.mkdir(exist_ok=True); o.to_parquet(out/'table.parquet',index=False); (out/'feats.txt').write_text('\n'.join(f)); print(o.shape)
c=pd.read_parquet(LAB/'table_county_final.parquet'); rc=(CNN/'transformer_rc/feats.txt').read_text().split('\n'); f=rc+H2+GE
o=c[KEY+['y']+f].merge(t,on=KEY); o['fc_p34']=o.rc_p34; out=CNN/'transformer_rc_ge'; out.mkdir(exist_ok=True); o.to_parquet(out/'table.parquet',index=False); (out/'feats.txt').write_text('\n'.join(f)); print(o.shape)
