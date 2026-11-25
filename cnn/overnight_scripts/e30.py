import sys; sys.path.insert(0,'cnn')
from lab import *
from gefs_features import GE
from history2_features import H2
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base(); cu=d[KEY+['customers']]
def cap(p,frac=0.2):
    p=p.merge(cu,on=KEY); p['out']=p.y*p.customers; p['pout']=p.pred*p.customers
    p=p.groupby('storm_id').filter(lambda g:(g.y>0.2).sum()>=5)
    return p.groupby('storm_id').apply(lambda g:g.nlargest(max(1,int(round(frac*len(g)))),'pout').out.sum()/g.out.sum())
base_=load('Q2_S+GE+H2'); print('unweighted: top10 %.3f top20 %.3f'%(cap(base_,.1).mean(),cap(base_).mean()))
d['w_lin']=(d.customers/d.customers.mean()).clip(0.02,50); d['w_sqrt']=np.sqrt(d.customers/d.customers.median()).clip(0.1,10)
for w in ('w_sqrt','w_lin'):
    p=loso(d,FH+GE+H2,f'AC_{w}',weight_col=w,n_jobs=6); score(p,f'AC_{w}','Q2_S+GE+H2',note=f'report protocol: REF+GEFS+H2 trained with weight {w} (customers)')
    df=cap(p)-cap(base_); bs=np.random.default_rng(0).choice(df.to_numpy(),(2000,len(df))).mean(1)
    print('  customers covered: top10 %.3f top20 %.3f | change top20 %+.3f (%.3f to %.3f)'%(cap(p,.1).mean(),cap(p).mean(),df.mean(),*np.percentile(bs,[2.5,97.5])))
# predict customers out directly: target = share out, but trained on the raw scale with customer weights
p=loso(d,FH+GE+H2,'AC_raw_wlin',target='raw',weight_col='w_lin',n_jobs=6); score(p,'AC_raw_wlin','Q2_S+GE+H2',note='report protocol: raw-scale target with customer weights')
df=cap(p)-cap(base_); print('  customers covered: top10 %.3f top20 %.3f | change top20 %+.3f'%(cap(p,.1).mean(),cap(p).mean(),df.mean()))
