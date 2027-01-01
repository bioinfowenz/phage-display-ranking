"""Discrimination with cluster bootstrap. Fixed scores only, no refitting to assays."""
from risk import *
from sklearn.metrics import precision_recall_curve,roc_auc_score,average_precision_score
a=pd.read_parquet(R/'D3_analysis.parquet')
b=pd.read_parquet(R/'D4_analysis.parquet')
rng=np.random.default_rng(510012)
def weights(d,stratified=False):
    # Use the same multiplicities for all scores, AP, and both AUC estimands.
    code,cl=pd.factorize(d.cluster);n=len(cl)
    M=np.ones((BS+1,n),dtype=np.int16)
    if stratified:
        assert d.groupby('cluster').target.nunique().max()==1
        for _,g in d.groupby('target'):
            ii=np.flatnonzero(cl.isin(g.cluster));M[1:,ii]=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),BS)
    else:M[1:]=rng.multinomial(n,np.full(n,1/n),BS)
    return M[:,code]
def div(x,y):
    with np.errstate(invalid='ignore',divide='ignore'):return np.where(y>0,x/y,np.nan)
def stats_for(score,y,W,ap=False):
    # Descending distinct score blocks, with half credit for within-block ties.
    o=np.argsort(-score,kind='stable')
    seg=np.r_[0,np.flatnonzero(np.diff(score[o])!=0)+1]
    A=np.add.reduceat(W[:,o]*y[o],seg,axis=1,dtype=np.float64)
    B=np.add.reduceat(W[:,o]*(1-y[o]),seg,axis=1,dtype=np.float64)
    tp=A.cumsum(1);fp=B.cumsum(1)
    num=(B*(tp-.5*A)).sum(1)
    den=tp[:,-1]*fp[:,-1]
    if not ap:return num,den
    pre=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)
    return div(num,den),div((pre*A).sum(1),tp[:,-1])
def distribution(d,score,Y,W):
    y=d[Y].to_numpy(float);s=d[score].to_numpy(float)
    assert np.isfinite(y).all() and np.isfinite(s).all()
    auc,ap=stats_for(s,y,W,True)
    num=den=0.
    for ii in d.groupby('target').indices.values():
        u,v=stats_for(s[ii],y[ii],W[:,ii]);num=num+u;den=den+v
    if len(set(y))==2:
        np.testing.assert_allclose([auc[0],ap[0]],[roc_auc_score(y,s),average_precision_score(y,s)],atol=1e-9)
    return dict(auc=auc,within=div(num,den),ap=ap,pairs=int(den[0]),prevalence=div(W@y,W.sum(1)))
def stat(z,k):
    v=z[1:][np.isfinite(z[1:])]
    lo,hi=np.quantile(v,[.025,.975]) if len(v) and np.isfinite(z[0]) else (np.nan,np.nan)
    return {k:z[0],k+'_lo':lo,k+'_hi':hi,k+'_valid':len(v)}
rows=[];deltas=[];samples={};pr=[]
common=['risk','length_score','composition_score','length','BSA_M4','TGFb_M4','BV_M4','without_BV','without_TGFb','without_BSA','percentile','risk_binary']
seeds=[f'risk_seed{j}' for j in range(5)]
def test(dataset,name,frame,scores=['risk'],Y='event'):
    d=frame.loc[frame[Y].notna()].reset_index(drop=True)
    W=weights(d,dataset=='D3');y=d[Y].to_numpy(float);ref=None
    for s in scores:
        values=distribution(d,s,Y,W)
        info=dict(dataset=dataset,analysis=name,score=s,n=len(d),clusters=d.cluster.nunique(),events=int(y.sum()),prevalence=y.mean(),pairs=values['pairs'])
        row=info.copy()
        for k in ['auc','within','ap']:
            row.update(stat(values[k],k));samples[f'{dataset}_{name}_{s}_{k}']=values[k]
        row.update(stat(values['ap']-values['prevalence'],'ap_minus_rate'))
        rows.append(row)
        if ref is None:ref=values
        elif name=='primary':
            rec=info.copy()
            for k in ['auc','within','ap']:rec.update(stat(ref[k]-values[k],'delta_'+k))
            deltas.append(rec)
        if name=='primary' and dataset=='D4' and s in ['risk','composition_score','length_score']:
            pp,rr,_=precision_recall_curve(y,d[s])
            pr.extend([dict(score=s,recall=r,precision=p)for p,r in zip(pp,rr)])
        if s=='risk':print(dataset,name,len(y),int(y.sum()),'AUC,within,AP',*[round(row[k],3) for k in ['auc','within','ap']],flush=True)
test('D3','primary',a,common+['R3','published','paired_rule']+seeds)
for target,x in a.groupby('target'):test('D3',target,x,['risk','R3','published','composition_score'])
test('D3','author_labels',a,['risk','published'],'event_author')
test('D3','confident',a[a.confident])
test('D3','normal_strength',a[a.strength=='normal'])
test('D3','strict',a[(a.strength=='normal')&a.confident&~a.question])
test('D3','no_question',a[~a.question])
test('D3','all_non_anti',a,['risk'],'not_anti')
test('D3','not_in_class',a[~a.any_in_A])
test('D3','present_class',a[a.any_in_A])
test('D4','primary',b,common+['raw_risk']+seeds)
for value,label in [(0,'medium_pass'),(1,'medium_fail')]:test('D4',label,b.assign(event=b.event.fillna(value)))
test('D4','separate_ROBO',b.assign(target=b.source_target))
test('D4','length_n100',b[~b.sparse_length])
test('D4','remove_repeat',b[~b.repeated_key])
for t,x in b.groupby('target'):
    test('D4','antigen_'+t,x,['risk','composition_score'])
    test('D4','omit_'+t,b[b.target!=t])
for lc,x in b.groupby('LC'):test('D4','light_'+lc,x)
# Additional within-background analyses, keeping the same cluster membership.
test('D4','target_LC',b.assign(target=b.target+'_'+b.LC),['risk','composition_score','length_score'])
test('D4','target_LC_len',b.assign(target=b.target+'_'+b.LC+'_'+b.length.astype(str)),['risk','composition_score'])
test('D3','BV_author',a,['BV_M4'],'event_author')
test('D3','BV_not_in_class',a[~a.any_in_A],['BV_M4'])
test('D3','BV_strict',a[(a.strength=='normal')&a.confident&~a.question],['BV_M4'])
write(R,'18_discrimination.csv',rows)
write(R,'19_paired_differences.csv',deltas)
np.savez_compressed(R/'20_bootstrap.npz',**samples)
write(R,'21_PR.csv',pr)
# The top six are drawn from all 24 per target. Negative and ambiguous outcomes keep their own categories.
picked=[];six=[];conf=[]
for t,x in a.groupby('target'):
    for s in ['risk','R3','length_score','composition_score']:
        v=x.sort_values([s,'key'],ascending=[s!='R3',True]).iloc[:6]
        for j,r in enumerate(v.itertuples(),1):
            picked.append(dict(target=t,score=s,rank=j,id=r.id,key=r.key,value=getattr(r,s),experiment=r.experiment,author=r.author))
        six.append(dict(target=t,score=s,n=len(v),anti=v.experiment.str.startswith('anti-id').sum(),Fc=(v.experiment=='Fc binder').sum(),
             no_binding=(v.experiment=='no binding').sum(),other=(v.experiment=='not specific').sum(),author_Fc=(v.author=='Fc binder').sum(),
             pool_anti=x.experiment.str.startswith('anti-id').sum(),expected_anti=6*x.experiment.str.startswith('anti-id').mean(),
             tied_at_cutoff=(x[s]==v[s].iat[-1]).sum()))
    for s in ['risk_binary','published','paired_rule']:
        for Y in ['event','event_author']:
            w=x.dropna(subset=[Y]);tn,fp,fn,tp=confusion(w[Y],w[s])
            conf.append(dict(target=t,score=s,endpoint=Y,tn=tn,fp=fp,fn=fn,tp=tp,sensitivity=tp/(tp+fn),specificity=tn/(tn+fp)))
write(R,'22_D3_top6.csv',six);write(R,'23_D3_top6_rows.csv',picked);write(R,'24_D3_rules.csv',conf)
summary=[]
for label,x in [('D3',a),('D4',b)]:
    for (t,v),g in x.groupby(['target','assay_label']):
        summary.append(dict(cohort=label,target=t,label=v,n=len(g),median=g.risk.median(),q25=g.risk.quantile(.25),q75=g.risk.quantile(.75)))
    for v,g in x.groupby('assay_label'):
        summary.append(dict(cohort=label,target='All',label=v,n=len(g),median=g.risk.median(),q25=g.risk.quantile(.25),q75=g.risk.quantile(.75)))
write(R,'25_distributions.csv',summary)
