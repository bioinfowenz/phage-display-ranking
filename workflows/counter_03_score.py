"""Fit calibration to training OOF predictions, then score identities without reading assay labels."""
from risk import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
import torch,importlib
base=importlib.import_module('cnn')
def platt(x,y):
    lr=LogisticRegression(penalty=None,solver='lbfgs',tol=1e-10,max_iter=1000)
    lr.fit(logodds(x)[:,None],y)
    return float(lr.intercept_[0]),float(lr.coef_[0,0])
def apply(x,a,b):return expit(a+b*logodds(x))
def metrics(y,x):return dict(auc=roc_auc_score(y,x),ap=average_precision_score(y,x),brier=brier_score_loss(y,x))
cv=[];perf=[];cal=[];models={};bins=[];hists=[]
for t in TASK:
    d=mat(t);y=d['y'];S=np.full((len(y),5),np.nan)
    for j,seed in enumerate(SEEDS):
        for f in [-1,0,1,2,3,4]:
            with np.load(OOF/f'{t}_{f}_{j}.npz') as x:
                ii=x['index'];assert np.array_equal(ii,np.flatnonzero(d['fold']==f)) and seed==x['seed']
                assert len(ii)+x['ntrain']==len(y)
                S[ii,j]=x['pred']
                hists.append(dict(task=t,seed=seed,fold=f,ntrain=int(x['ntrain']),**{f'loss{e+1}':loss for e,loss in enumerate(x['loss'])}))
    assert np.isfinite(S).all()
    frame=pd.DataFrame(dict(task=t,key=d['key'],cluster=d['g'],fold=d['fold'],label=y))
    for j in range(5):frame[f'seed{j}']=S[:,j]
    for kind in FORM:
        x=S.mean(1) if kind=='M4' else np.load(OOF/f'{t}_{kind}.npy')
        a,b=platt(x,y);xp=apply(x,a,b)
        models[t,kind]=(a,b,np.sort(xp))
        cal.append(dict(task=t,model=kind,intercept=a,slope=b,n=len(y),prevalence=y.mean(),raw_brier=brier_score_loss(y,x),**metrics(y,xp)))
        frame[kind+'_raw']=x;frame[kind]=xp
        for f in range(5):
            ix=d['fold']==f
            perf.append(dict(task=t,model=kind,fold=f,n=ix.sum(),pos=y[ix].sum(),**metrics(y[ix],x[ix])))
        for j,ix in enumerate(np.array_split(np.argsort(xp,kind='stable'),10)):
            bins.append(dict(task=t,model=kind,bin=j+1,n=len(ix),mean_score=xp[ix].mean(),observed=y[ix].mean()))
    cv.append(frame)
write(R,'05_fit_history.csv',hists);write(R,'06_calibration.csv',cal);write(R,'07_fold_metrics.csv',perf)
write(R,'08_calibration_bins.csv',bins)
pd.concat(cv,ignore_index=True).to_parquet(R/'09_training_oof.parquet',index=False)
dump(FIT/'calibration.json',{f'{t}_{k}':dict(intercept=a,slope=b) for (t,k),(a,b,_) in models.items()})
# Checkpoint hash list covers weights, calibration coefficients and reference ranks.
frozen=[dict(file=str(p.relative_to(ROOT)),sha256=sha(p)) for p in sorted(FIT.iterdir()) if p.suffix in {'.pt','.json','.npz'}]
frozen.append(dict(file=str((R/'09_training_oof.parquet').relative_to(ROOT)),sha256=sha(R/'09_training_oof.parquet')))
write(R,'fit_code.csv',[dict(module=p.name, sha256=sha(p)) for p in sorted(CODE_ROOT.glob('*.py'))])
write(R,'10_model_hashes.csv',frozen)
print(pd.DataFrame(cal).round(4).to_string(index=False),flush=True)
out=tab(3);d=mat('holdout');assert np.array_equal(out.key,d['key'])
X=base.features(d['x'])
for t in TASK:
    preds=[]
    for j in range(5):
        net=base.CNN()
        net.load_state_dict(torch.load(FIT/f'{t}_{j}.pt',weights_only=True,map_location='cpu'))
        s=base.predict(net,X,torch.arange(len(out))).sigmoid().numpy().astype(float)
        preds.append(s);out[f'{t}_seed{j}']=s
    for k in FORM:
        a,b,dist=models[t,k]
        if k=='M4':
            raw=np.mean(preds,axis=0)
        else:
            with np.load(FIT/f'{t}_{k}.npz') as model:
                raw=expit(features(d['x'],k)@model['coef']+model['intercept'])
        score=apply(raw,a,b);out[t+'_'+k]=score
        if k=='M4':
            out[t+'_raw']=raw
            out[t+'_percentile']=(np.searchsorted(dist,score,'left')+np.searchsorted(dist,score,'right'))/(2*len(dist))
for k,target in zip(FORM+['percentile'],['risk','length_score','composition_score','percentile']):
    out[target]=out[[t+'_'+k for t in TASK]].max(axis=1)
for t in TASK:out['without_'+t]=out[[k+'_M4' for k in TASK if k!=t]].max(axis=1)
out['dominant']=out[[k+'_M4' for k in TASK]].idxmax(axis=1).str.split('_').str[0]
out['risk_binary']=(out.risk>=.5).astype(int)
out['length_n_min']=out[[t+'_length_n'for t in TASK]].min(axis=1)
for j in range(5):
    out[f'risk_seed{j}']=np.max([apply(out[f'{t}_seed{j}'].values,*models[t,'M4'][:2]) for t in TASK],axis=0)
assert out.risk.between(0,1).all() and out.all_length_support.all()
out.to_parquet(R/'11_scores_locked.parquet',index=False)
write(R,'11_scores_locked.csv',out)
(R/'11_scores_locked.sha256').write_text(sha(R/'11_scores_locked.parquet')+'\n')
print(out.groupby('cohort').risk.describe().round(4))
