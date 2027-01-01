"""Regenerate the retrospective Fc/PSR analysis from locked scores, without changing predictors."""
from pathlib import Path
import os,sys,hashlib
import numpy as np
import pandas as pd
C=Path(__file__).resolve().parent
from study import ROOT as P, PUB as pub
F=P/'counter'
D=P/'fig6'
portable=True
D.mkdir(exist_ok=True,parents=True)
def write(name,rows):
    pd.DataFrame(rows).to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def ip(i):return next(F.glob(f'{i:02}_*.csv'))
def read(i):return pd.read_csv(ip(i),float_precision='round_trip')
def same(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
log=[]
def record(p,h):
    assert sha(p)==h,p.name
    log.append([p.name,h,'PASS'])
record(F/'11_scores_locked.parquet',(F/'11_scores_locked.sha256').read_text().strip())
for q in ['D3','D4']:
    x=pd.read_parquet(F/(q+'_analysis.parquet'))
    locked=pd.read_parquet(F/'11_scores_locked.parquet').query('cohort==@q').set_index('id')
    baseline=locked.loc[x.id]
    for col in ['key','cluster','risk','length_score','composition_score','dominant','BSA_M4','TGFb_M4','BV_M4']:
        assert (x[col].values==baseline[col].values).all(),col
    for mode,s in [('M4','risk'),('length','length_score'),('composition','composition_score')]:
        cols=[n+'_'+mode for n in ['BSA','TGFb','BV']]
        same(x[cols].max(axis=1),x[s])
    if q=='D3':
        a=x
        if not portable and pub.is_dir():
            z=pd.read_csv(pub/'D3_48/TableS1.csv').set_index('NY').loc[a.id]
            assert np.array_equal(z['Experiment Result'].values,a.experiment)
            assert np.array_equal(z['Ground-truth labels'].values,a.author)
            same(z['On-target R3'],a.R3)
    else:
        b=x
        if not portable and pub.is_dir():
            z=pd.read_csv(next((pub/'D4_Kothiwal').glob('00Library*')),header=None,skiprows=2).set_index(0).loc[b.id]
            assert (z[8].values==b.PSR.values).all() and (z[3].values==b.LC.values).all()
            assert (z[4].str[3:].map(lambda s:hashlib.sha256(s.encode()).hexdigest()[:20]).values==b.key.values).all()
        raw=pd.read_parquet(F/'11_scores_locked.parquet').query('cohort=="D4_raw"').set_index('id').loc[b.id]
        same(raw.risk,b.raw_risk)
assert len(a)==48 and a.event.notna().sum()==41 and len(b)==486 and b.event.notna().sum()==482
assert a.groupby('target').size().eq(24).all() and a.discordant.sum()==5
assert b.PSR.value_counts().to_dict()=={'Pass':394,'Fail':88,'Medium':4}
a['outcome']=np.select([a.experiment.str.startswith('anti-id'),a.experiment.eq('Fc binder'),a.experiment.eq('no binding')],['Anti-id','Fc','None'],'Other')
aa=a.dropna(subset=['event']).reset_index(drop=True)
d=b.dropna(subset=['event']).reset_index(drop=True)
assert d.cluster.nunique()==461 and d.event.sum()==88
full=read(18).set_index(['dataset','analysis','score'])
dif=read(19).set_index(['dataset','analysis','score'])
def calc(g,s,by=(),Y='event'):
    i=np.where(g[Y].to_numpy()==1)[0];j=np.where(g[Y].to_numpy()==0)[0]
    l=np.ones((len(i),len(j)),bool)
    for key in by:
        x=g[key].to_numpy()
        l&=x[i,None]==x[j]
    v=g[s].to_numpy()
    z=np.sign(v[i,None]-v[j])[l]
    return (len(z),.5+.5*z.mean() if len(z) else np.nan)
def calc_ap(g,s):
    t=g.groupby(s).event.agg(['size','sum']).sort_index(ascending=False)
    return ((t['sum'].cumsum()/t['size'].cumsum())*t['sum']).sum()/t['sum'].sum()
def rank(g,c,low=False):
    return g.sort_values([c,'key','id'],ascending=[low,True,True])
def top(g,c,n,low=False):
    h=rank(g,c,low)
    if n<len(h):assert h[c].iat[n-1]!=h[c].iat[n],(c,n,h[c].iat[n])
    return h.iloc[:n]
def interval(x):
    assert np.isfinite(x[0]) and np.isfinite(x[1:]).mean()>=.95
    return [x[0],*np.nanquantile(x[1:],[.025,.975])]
B=np.load(F/'20_bootstrap.npz')
for (co,az,s),r in full.iterrows():
    if co=='D3' and az=='primary':g=aa
    elif co=='D4' and az in ('primary','target_LC','target_LC_len'):g=d
    else:continue
    by=['target']+(['LC'] if az.startswith('target_LC') else [])+(['length'] if az.endswith('_len') else [])
    nn,au=calc(g,s,by)
    same([nn,au,calc(g,s)[1],calc_ap(g,s)],[r.pairs,r.within,r.auc,r.ap])
    for m in ['auc','ap','within']:
        arr=B[co+'_'+az+'_'+s+'_'+m]
        same(interval(arr),[r[m],r[m+'_lo'],r[m+'_hi']])
        if az=='primary' and (co,az,s) in dif.index:
            rr=dif.loc[co,az,s]
            same(interval(B[co+'_primary_risk_'+m]-arr),[rr['delta_'+m+x] for x in ['','_lo','_hi']])
assert calc(aa,'risk',['target'])[0]==209
same(calc(aa,'risk',['target'])[1],142/209)
assert calc(d,'risk')[0]==34672
write('01_Fc',a[['id','target','experiment','author','outcome','strength','confident','question','event','risk','R3','composition_score','cluster','any_in_A','BSA_M4','TGFb_M4','BV_M4']])
fclist=[];fcsum=[]
for t,u in a.groupby('target'):
    ref=set(top(u,'R3',6).id)
    for c in ['R3','risk','composition_score']:
        q=top(u,c,6,c!='R3')
        assert list(q.id)==list(read(23).query('target==@t and score==@c').id)
        fcsum.append(dict(target=t,score=c,shared=len(ref&set(q.id)),anti=(q.outcome=='Anti-id').sum(),Fc=(q.outcome=='Fc').sum(),none=(q.outcome=='None').sum(),other=(q.outcome=='Other').sum()))
        for j,o in enumerate(q.itertuples(),1):fclist.append(dict(target=t,score=c,rank=j,id=o.id,outcome=o.outcome,in_R3=o.id in ref))
write('02_Fc_lists',fclist);write('03_Fc_counts',fcsum)
lab=[]
for az in ['primary','Herceptin','Xolair','author_labels','confident','normal_strength','strict','not_in_class']:
    r=full.loc['D3',az,'risk']
    g=dict(primary=aa,Herceptin=aa[aa.target=='Herceptin'],Xolair=aa[aa.target=='Xolair'],author_labels=a.dropna(subset=['event_author']),confident=aa[aa.confident],normal_strength=aa[aa.strength=='normal'],strict=aa[(aa.strength=='normal')&aa.confident&~aa.question],not_in_class=aa[~aa.any_in_A])[az]
    n,auc=calc(g,'risk',['target'],'event_author' if az=='author_labels' else 'event')
    same([n,auc,len(g)],[r.pairs,r.within,r.n]);same(interval(B['D3_'+az+'_risk_within']),[r.within,r.within_lo,r.within_hi])
    lab.append(dict(label=az,n=r.n,valid=int(r.within_valid),pairs=n,auc=auc,lo=r.within_lo,hi=r.within_hi))
write('04_Fc_sensitivity',lab)
write('05_PSR',b[['id','target','source_target','LC','length','cluster','PSR','event','raw_risk','risk','composition_score','length_score','dominant','BSA_M4','TGFb_M4','BV_M4','without_BV','BSA_composition','TGFb_composition','BV_composition']])
write('06_calibration',read(8).query('model=="M4"'))
write('07_training',read(1).merge(read(6).query('model=="M4"')[['task','brier','auc']],on='task'))
write('08_quartiles',read(29))
qdata=read(29)
rng=np.random.default_rng(510061);ic,cl=pd.factorize(d.cluster);N=len(cl)
W=rng.multinomial(N,np.full(N,1/N),2000)[:,ic]
for c in ['risk','composition_score','raw_risk']:
    qq=pd.qcut(d[c],4,labels=False);res=[]
    for j in range(4):
        m=(qq==j).values
        g=d[m];w=W[:,m];tmp=np.r_[g.event.mean(),w@g.event.values/w.sum(1)]
        res.append(tmp)
        r=qdata[(qdata.score==c)&(qdata.quartile==str(j+1))].iloc[0]
        same([len(g),g.event.sum(),*interval(tmp)],[r.n,r.events,r.fraction,r.lo,r.hi])
    r=qdata[(qdata.score==c)&(qdata.quartile=='Q4-Q1')].iloc[0]
    same(interval(res[-1]-res[0]),[r.fraction,r.lo,r.hi])
write('09_PR',read(21))
pscores=['risk','composition_score','length_score','raw_risk']
write('10_discrimination',full.reset_index().query('analysis=="primary"'))
write('11_paired',dif.reset_index().query('analysis=="primary"'))
rank_rows=[];lists=[];overlap=[];swaps=[];blocks=[];K=[6,12,24,48];schools=['risk','composition_score','without_BV']
for s in schools:
    res=rank(d,s);dom='dominant'
    for j,row in enumerate(res.itertuples(),1):
        rank_rows.append(dict(score=s,rank=j,id=row.id,cluster=row.cluster,fail=int(row.event),cumulative=int(res.event.iloc[:j].sum()),CNN_max=row.dominant))
    for l,u in [(0,12),(12,24),(24,48),(48,121),(0,48),(0,121)]:
        part=res.iloc[l:u];m=dict(score=s,start=l+1,end=u,n=u-l,fail=int(part.event.sum()))
        for var in ['BV','TGFb','BSA']:
            e=part[part.dominant==var]
            m[var]=len(e);m[var+'_fail']=int(e.event.sum())
        blocks.append(m)
write('12_ranks',rank_rows);write('13_CNN_source',blocks)
for low in [False,True]:
    for k in K+[121]:
        sets=[]
        for c in schools:
            q=top(d,c,k,low); p=rank(d,c,low).drop_duplicates('cluster')[:k]
            sets.append(set(q.index))
            lists.append(dict(end='Low' if low else 'High',K=k,score=c,fail=int(q.event.sum()),pass_count=int(k-q.event.sum()),clusters=q.cluster.nunique(),fail_clusters=q.loc[q.event==1,'cluster'].nunique(),one_per_cluster=int(p.event.sum())))
        i,j,_=sets
        for name,t in [('CNN only',i-j),('Shared',i&j),('Comp. only',j-i)]:
            z=rank(d.loc[sorted(t)],'composition_score' if name=='Comp. only' else 'risk',low)
            m=dict(end='Low' if low else 'High',K=k,group=name)
            overlap.append({**m,'n':len(z),'fail':int(z.event.sum()),'pass_count':int(len(z)-z.event.sum())})
            for o in z.itertuples():swaps.append({**m,'id':o.id,'cluster':o.cluster,'fail':int(o.event)})
write('14_list_counts',lists);write('15_overlap',overlap);write('16_overlap_members',swaps)
ag=[]
for t,g in d.groupby('target'):
    row=dict(antigen=t,n=len(g),fail=int(g.event.sum()))
    drop=d[d.target!=t]
    for c,ab in zip(schools,['CNN','Comp','noBV']):
        row[ab+'_auc']=calc(g,c)[1];row[ab+'_omit_auc']=calc(drop,c)[1]
        for k in [6,12]:row[ab+'_top'+str(k)]=int(top(g,c,k).event.sum())
        for k in K:row[ab+'_omit_top'+str(k)]=int(top(drop,c,k).event.sum())
    same([row['CNN_auc'],row['CNN_omit_auc']],[full.loc['D4','antigen_'+t,'risk'].auc,full.loc['D4','omit_'+t,'risk'].auc])
    ag.append(row)
write('17_antigens',ag)
sites=[]
for az,by in [('pooled',[]),('primary',['target']),('target_LC',['target','LC']),('target_LC_len',['target','LC','length'])]:
    groups=[g for _,g in d.groupby(by)] if by else [d]
    ok=[g for g in groups if g.event.nunique()==2]
    n,au=calc(d,'risk',by);comp=calc(d,'composition_score',by)[1]
    key='primary' if not by else az;metric='within' if by else 'auc'
    x,y=[B['D4_'+key+'_'+s+'_'+metric] for s in schools[:2]]
    diff,lo,hi=interval(y-x);same(diff,comp-au)
    sites.append(dict(pairs=az,groups=len(groups),informative=len(ok),n=sum(map(len,ok)),pair_n=n,CNN=au,Comp=comp,delta=diff,lo=lo,hi=hi))
write('18_matching',sites)
write('19_associations',read(26))
seed=[]
for j in range(5):
    c='risk_seed'+str(j);g=rank(d,c)
    for k in K:seed.append(dict(run=j+1,K=k,fail=int(top(g,c,k).event.sum()),auc=calc(g,c)[1],ap=calc_ap(g,c)))
write('20_runs',seed)
# The 80% subpools are paired perturbations, not confidence intervals.
rng=np.random.default_rng(6122801);ix=np.zeros((1000,N),bool)
for i in range(1000):ix[i,rng.choice(N,int(N*.8),replace=False)]=True
samples=[];summ=[];tiecheck=[]
for low in [False,True]:
    results={};alt={}
    for c in schools[:2]:
        u=rank(d,c,low); mask=ix[:,ic[u.index]]
        y=u.event.values.astype(int);v=np.cumsum(mask,1)
        for k in K:
            loc=(v==k).argmax(1)
            ties=(u[c].to_numpy()[loc]==u[c].to_numpy()[loc+1])&mask[np.arange(1000),loc+1]
            alt[c,k]=ties*(y[loc+1]-y[loc])
            results[c,k]=((mask & (v<=k))*y).sum(1)
    for k in K:
        x,y=[results[c,k] for c in schools[:2]];z=y-x;way='Low' if low else 'High'
        rev=z+alt['composition_score',k]-alt['risk',k]
        tiecheck.append(dict(end=way,K=k,n_changed=(rev!=z).sum(),more=(rev>0).sum(),same=(rev==0).sum(),fewer=(rev<0).sum(),median=np.median(rev)))
        for j in range(1000):samples.append(dict(end=way,K=k,draw=j+1,CNN=x[j],Comp=y[j],difference=z[j]))
        summ.append(dict(end=way,K=k,retained_clusters=int(N*.8),runs=1000,more=(z>0).sum(),same=(z==0).sum(),fewer=(z<0).sum(),median=np.median(z),minimum=z.min(),maximum=z.max(),q025=np.quantile(z,.025),q975=np.quantile(z,.975)))
write('27_tie_reversal',tiecheck);write('21_subpool_summary',summ);write('22_subpools',samples)
# Task-level and matched removal analyses. Recompute maxima using both locked score families.
test=[]
for m,model in [('M4','CNN'),('composition','Comp')]:
    for label,tasks in [('All',['BSA','TGFb','BV']),('BSA',['BSA']),('TGFb',['TGFb']),('BV',['BV']),('No BSA',['TGFb','BV']),('No TGFb',['BSA','BV']),('No BV',['BSA','TGFb'])]:
        h=[t+'_'+m for t in tasks]
        x=aa.assign(v=aa[h].max(axis=1));y=d.assign(v=d[h].max(axis=1),mx=d[h].idxmax(axis=1))
        rec=dict(model=model,task=label,Fc=calc(x,'v',['target'])[1],PSR=calc(y,'v')[1],AP=calc_ap(y,'v'))
        for k in K:
            g=top(y,'v',k)
            rec['top'+str(k)]=int(g.event.sum())
            for t in ['BSA','TGFb','BV']:rec['n'+t+str(k)]=(g.mx==t+'_'+m).sum()
        test.append(rec)
write('23_screens',test)
rows=[]
for ds,endpoint in [('D3','within'),('D4','auc')]:
    for s in ['risk','BSA_M4','TGFb_M4','BV_M4','without_BV','without_TGFb','without_BSA','composition_score','length_score']:
        a0,lo,hi=interval(B[f'{ds}_primary_{s}_{endpoint}'])
        rows.append(dict(cohort=ds,score=s,auc=a0,lo=lo,hi=hi))
write('24_task_CI',rows)
write('25_sensitivity',full.reset_index().query("dataset=='D4' and score=='risk'"))
write('26_light_chains',read(17).query("by=='LC'"))
print('Verified',len(log),'hashes. Recomputed ranking, pairs, intervals, label sets, quartiles and task maxima.')
for tab in [fcsum,sites,summ,test]:print(pd.DataFrame(tab).round(4).to_string(index=False))
# Condition on identical stratum counts in the highest-K lists. Neither quotas nor ties use outcomes.
quota=[];qrows=[]
for k in K:
    for defs in [('target',),('LC',),('target','LC'),('target','LC','length')]:
        cols=list(defs)
        for ref in schools[:2]:
            base=top(d,ref,k)
            groups=base.groupby(cols).size().reset_index(name='slots')
            rec=dict(K=k,strata='_'.join(cols),reference=ref,groups=len(groups))
            ids=[]
            for c,label in zip(schools,['CNN','Comp']):
                sub=[]
                for _,row in groups.iterrows():
                    pool=d[(d[cols]==row[cols]).all(axis=1)]
                    take=top(pool,c,int(row.slots))
                    sub.append(take)
                    qrows.append(dict(K=k,strata=rec['strata'],reference=ref,model=label,group='|'.join(str(row[a])for a in cols),pool_n=len(pool),slots=int(row.slots),failed=int(take.event.sum()),selected='|'.join(take.id)))
                keep=pd.concat(sub)
                assert len(keep)==k and keep.id.nunique()==k
                assert keep.groupby(cols).size().equals(base.groupby(cols).size())
                if c==ref:assert set(keep.id)==set(base.id)
                rec[label]=int(keep.event.sum());ids.append(set(keep.id))
            rec['difference']=rec['Comp']-rec['CNN'];rec['overlap']=len(ids[0]&ids[1])
            quota.append(rec)
write('29_quota_counts',quota);write('30_quota_strata',qrows)
print(pd.DataFrame(quota).query('strata=="target_LC"').to_string(index=False))
