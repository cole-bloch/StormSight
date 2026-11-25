"""A utility's view: if crews are sent to the counties with the most predicted customers out, how much of the real
outage do they cover? For each storm, rank counties by predicted customers out (prediction x customers), take the
top 10% / 20%, and measure the share of the storm's real peak customers out that sits in them. A perfect forecast
and a naive one (rank by customers alone) are shown for scale. Storms with at least 5 hit counties only."""
import sys; sys.path.insert(0,'cnn')
from lab import *
d=pd.read_parquet(op.PROC/'modeling_table.parquet')[KEY+['customers']]
def cap(name,frac):
    p=(load(name) if isinstance(name,str) else name).merge(d,on=KEY); p['out']=p.y*p.customers; p['pout']=p.pred*p.customers
    p=p.groupby('storm_id').filter(lambda g:(g.y>0.2).sum()>=5)
    return p.groupby('storm_id').apply(lambda g:g.nlargest(max(1,int(round(frac*len(g)))),'pout').out.sum()/g.out.sum())
r=load('REF'); perfect=r.assign(pred=r.y); naive=r.assign(pred=1.0)
rows={}
for nm,x in (('rank by customers only',naive),('REF (report XGBoost)','REF'),('report blend (REF+TF)','REF+TF'),('new XGBoost (S+GE+H2:RCT-MC)','S+GE+H2:RCT-MC'),('new blend (FINAL_S_3way)','FINAL_S_3way'),('perfect forecast',perfect)):
    rows[nm]={f'top {int(f*100)}%':cap(x,f).mean() for f in (0.1,0.2)}
print(pd.DataFrame(rows).T.round(3).to_string())
a,b=cap('FINAL_S_3way',0.2),cap('REF+TF',0.2); df=(a-b); bs=np.random.default_rng(0).choice(df.to_numpy(),(2000,len(df))).mean(1)
print('storms',len(a),'| new blend vs report blend, top 20%%: %+.3f (%.3f to %.3f), better in %d'%(df.mean(),*np.percentile(bs,[2.5,97.5]),(df>0).sum()))
