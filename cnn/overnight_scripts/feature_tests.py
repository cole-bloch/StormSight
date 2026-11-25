import sys; sys.path.insert(0,'cnn')
from lab import *
from lab import _fit_predict
from gefs_features import GE
from history2_features import H2
import statsmodels.api as sm, xgboost as xgb
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
OUT=Path(sys.argv[1])
d=pd.read_parquet(LAB/'table_storm_final.parquet'); _,FH=base(); F=FH+H2+GE
print(len(d), d.storm_id.nunique(), len(F), d[F].isna().mean().sort_values().tail(8).round(3).to_dict())
# ---- OLS on the log target, standardised inputs, storm-clustered standard errors
X=d[F].copy(); X=(X.fillna(X.median())-X.median())/ (X.std()+1e-9)
X['ge_missing']=d.ge_gust_max.isna().astype(float)
y=np.log10(d.y+EPS)
m=sm.OLS(y,sm.add_constant(X)).fit(cov_type='cluster',cov_kwds={'groups':d.storm_id.astype('category').cat.codes})
Xv=X[F].to_numpy(); V=[vif(Xv,i) for i in range(len(F))]
t=pd.DataFrame({'coef':m.params[F],'p_ols':m.pvalues[F],'vif':V})
print('OLS R2',round(m.rsquared,3))
C=X[F].corr(method='spearman').abs(); pairs=[(a,b,C.loc[a,b]) for i,a in enumerate(F) for b in F[i+1:] if C.loc[a,b]>0.85]
print('pairs |spearman|>0.85:'); [print(f'  {a:28s} {b:28s} {c:.2f}') for a,b,c in sorted(pairs,key=lambda x:-x[2])]
# ---- the XGBoost itself: shuffle one input inside the held-out storm (leave-one-storm-out), 5 shuffles
def fold(h):
    tr,te=d[d.storm_id!=h],d[d.storm_id==h]
    mdl=xgb.XGBRegressor(**XGB_PARAMS,random_state=0).fit(tr[F],np.log10(tr.y+EPS))
    pr=lambda Z: np.clip(10**mdl.predict(Z[F])-EPS,0,1)
    r=lambda p: spearmanr(te.y,p).statistic
    p0=pr(te); rng=np.random.default_rng(0); out={'storm_id':h,'gain':mdl.feature_importances_}
    dr,dm=[],[]
    for f in F:
        a,b=[],[]
        for _ in range(5):
            Z=te.copy(); Z[f]=rng.permutation(Z[f].to_numpy()); p=pr(Z); a.append(r(p0)-r(p)); b.append(np.abs(te.y-p).mean()-np.abs(te.y-p0).mean())
        dr.append(np.mean(a)); dm.append(np.mean(b))
    # nested selection: keep the top k inputs by training gain, refit
    order=np.argsort(-mdl.feature_importances_); top={}
    for k in (10,20,30):
        Fk=[F[i] for i in order[:k]]
        top[k]=np.clip(10**xgb.XGBRegressor(**XGB_PARAMS,random_state=0).fit(tr[Fk],np.log10(tr.y+EPS)).predict(te[Fk])-EPS,0,1)
    return dict(out,dr=np.array(dr),dm=np.array(dm),pred=pd.DataFrame({'storm_id':h,'fips':te.fips.values,'y':te.y.values,'full':p0,**{f'top{k}':v for k,v in top.items()}}))
R=Parallel(n_jobs=8)(delayed(fold)(h) for h in sorted(d.storm_id.unique()))
DR=np.array([r['dr'] for r in R]); DM=np.array([r['dm'] for r in R]); rng=np.random.default_rng(0)
b=rng.integers(0,len(R),(4000,len(R)))
bs=np.nanmean(DR[b],1)                      # (4000, features)
t['perm_drho']=np.nanmean(DR,0); t['lo']=np.percentile(bs,2.5,0); t['hi']=np.percentile(bs,97.5,0)
t['p_perm']=np.minimum(1,2*np.minimum((bs<=0).mean(0),(bs>=0).mean(0)))
t['perm_dmae']=DM.mean(0); t['gain']=np.mean([r['gain'] for r in R],0)
t=t.sort_values('perm_drho',ascending=False); t.to_csv(OUT/'feature_tests.csv')
pd.set_option('display.width',250); print(t.round(4).to_string())
P=pd.concat([r['pred'] for r in R],ignore_index=True)
for c in ('full','top30','top20','top10'):
    score(P.rename(columns={c:'pred'})[KEY+['y','pred']],c,ref=None if c=='full' else P.rename(columns={'full':'pred'})[KEY+['y','pred']],record=False)
