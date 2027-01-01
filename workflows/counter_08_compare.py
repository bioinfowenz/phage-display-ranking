"""Paired retrospective checks from fixed assay scores. No model refitting."""
from pathlib import Path
import numpy as np,pandas as pd
from study import ROOT, CODE_ROOT
import io, zipfile
F, D, R = ROOT/'counter', ROOT/'screen_checks', ROOT/'fig6'
D.mkdir(exist_ok=True,parents=True)
def agree(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
def save(x,name):pd.DataFrame(x).to_csv(D/name,index=False,float_format='%.13g')
def read(i):return pd.read_csv(next(R.glob(f'{i:02}_*.csv')))
d=pd.read_parquet(F/'D4_analysis.parquet').dropna(subset=['event']).reset_index(drop=True)
assert (len(d),d.cluster.nunique(),d.event.sum())==(482,461,88)
S=['risk','composition_score'];ks=[6,12,24,48]
def rank(g,s,low=False):
 return g.sort_values([s,'key','id'],ascending=[low,True,True])
ic,cl=pd.factorize(d.cluster);N=len(cl)
rng=np.random.default_rng(6122801)
m=np.zeros((1000,N),bool)
for j in range(1000):m[j,rng.choice(N,368,replace=False)]=1
pools=read(22);sums=read(21);cnt=read(14);run=read(20)
for way in ['High','Low']:
 for c0,label in zip(S,['CNN','Comp']):
  a=rank(d,c0,way=='Low')
  sel=m[:,ic[a.index]];cum=sel.cumsum(axis=1);y=a.event.to_numpy()
  for k in ks:
   vals=((sel & (cum<=k))*y).sum(axis=1)
   z=pools.query('end==@way and K==@k').sort_values('draw');agree(vals,z[label])
   row=cnt.query('end==@way and K==@k and score==@c0').iloc[0]
   agree([a.iloc[:k].event.sum(),a.iloc[:k].cluster.nunique(),a.drop_duplicates('cluster').iloc[:k].event.sum()],[row.fail,row.clusters,row.one_per_cluster])
 for k in ks:
  z=pools.query('end==@way and K==@k');v=z.Comp-z.CNN;agree(v,z.difference)
  h=sums.query('end==@way and K==@k').iloc[0]
  agree([len(v),(v>0).sum(),(v==0).sum(),(v<0).sum(),v.median(),v.min(),v.max(),*np.quantile(v,[.025,.975])],[h.runs,h.more,h.same,h.fewer,h['median'],h.minimum,h.maximum,h.q025,h.q975])
save(sums,'01_subpools.csv')
H=[]
for k in ks:
 r=run[run.K==k].sort_values('run').fail.to_list()
 agree(r,[rank(d,'risk_seed'+str(j))[:k].event.sum() for j in range(5)])
 z=dict(K=k,**{f'run{j+1}':v for j,v in enumerate(r)},minimum=min(r),median=np.median(r),maximum=max(r))
 for c0,label in zip(S,['CNN','Comp']):
  h=cnt.query('K==@k and score==@c0').set_index('end')
  un=rank(d,c0);high=un.iloc[:k];cap=un.drop_duplicates('cluster').iloc[:k]
  lost=high[~high.id.isin(cap.id)];added=cap[~cap.id.isin(high.id)]
  assert len(lost)==len(added)==k-high.cluster.nunique() and lost.event.sum()==added.event.sum()
  z[label+'_replaced']=len(lost)
  z[label+'_fail_out']=int(lost.event.sum());z[label+'_fail_in']=int(added.event.sum())
  for nm,way,field in [('top','High','fail'),('capped','High','one_per_cluster'),('low','Low','fail'),('clusters','High','clusters')]:
   z[label+'_'+nm]=int(h.loc[way,field])
 H.append(z)
save(H,'02_runs.csv')
# Recreate original random stream and verify the complete AUROC/AP bootstrap series.
a=pd.read_parquet(F/'D3_analysis.parquet');fc=a.dropna(subset=['event'])
rng=np.random.default_rng(510012)
def W(t,strat):
 code,c=pd.factorize(t.cluster);n=len(c)
 X=np.ones((2001,n),np.int32)
 for indices in ([np.flatnonzero(c.isin(g.cluster)) for _,g in t.groupby('target')] if strat else [np.arange(n)]):
  L=len(indices);X[1:,indices]=rng.multinomial(L,np.full(L,1/L),2000)
 return X[:,code]
wc=W(fc,True)
for col,sub in [*[('event',tmp) for _,tmp in a.groupby('target')],('event_author',a),('event',a[a.confident]),('event',a[a.strength=='normal']),('event',a[(a.strength=='normal')&a.confident&~a.question]),('event',a[~a.question]),('not_anti',a),('event',a[~a.any_in_A]),('event',a[a.any_in_A])]:
 W(sub.dropna(subset=[col]),True)
wp=W(d,False)
def metrics(s):
 v=s.to_numpy();o=np.argsort(-v,kind='stable')
 idx=np.r_[0,np.flatnonzero(np.diff(v[o])!=0)+1]
 y=d.event.to_numpy()[o];p=np.add.reduceat(wp[:,o]*y,idx,axis=1)
 tot=np.add.reduceat(wp[:,o],idx,axis=1);neg=tot-p
 tp=p.cumsum(1);n=tot.cumsum(1)
 auc=((tp-.5*p)*neg).sum(1)/(tp[:,-1]*neg.sum(1))
 ap=(np.divide(tp,n,out=np.zeros_like(tp),where=n>0)*p).sum(1)/tp[:,-1]
 return np.array([auc,ap])
boot=np.load(F/'20_bootstrap.npz')
tab=read(23);rows=[];delta_records=[];list_records=[]
for t in ['All','No BSA','No TGFb','No BV','BSA','TGFb','BV']:
 screens=[s for s in ['BSA','TGFb','BV'] if t=='All' or (t.startswith('No ') and t!='No '+s) or t==s]
 z=dict(task=t);series=[]
 for label,suffix in [('CNN','M4'),('Comp','composition')]:
  q=tab[(tab.task==t)&(tab.model==label)].iloc[0]
  scores=d[[a+'_'+suffix for a in screens]].max(axis=1)
  r=rank(d.assign(s=scores),'s');v=metrics(scores);series.append(v)
  agree(v[:,0],[q.PSR,q.AP])
  if t=='All' or label=='CNN':
   ss=('risk' if label=='CNN' else 'composition_score') if t=='All' else t.replace('No ','without_') if t.startswith('No ') else t+'_M4'
   for j,metric in enumerate(['auc','ap']):agree(v[j],boot[f'D4_primary_{ss}_{metric}'])
  z[label+'_auc'],z[label+'_ap']=v[:,0]
  for k in ks:
   c=int(r.iloc[:k].event.sum());assert c==q['top'+str(k)]
   z[label+'_top'+str(k)]=c
 for metric,v in zip(['auc','ap'],series[1]-series[0]):
  z[metric],z[metric+'_lo'],z[metric+'_hi']=v[0],*np.quantile(v[1:],[.025,.975])
 for k in ks:z['d'+str(k)]=z['Comp_top'+str(k)]-z['CNN_top'+str(k)]
 delta_records.append(series[1]-series[0])
 for lab,suf in [('CNN','M4'),('Comp','composition')]:
  sc=d[[a+'_'+suf for a in screens]].max(axis=1)
  h=rank(d.assign(s=sc),'s',False)
  l=rank(d.assign(s=sc),'s',True)
  for k in (12,48):
   assert int(h.iloc[:k].event.sum())==z[lab+'_top'+str(k)]
   assert h.iloc[k-1].s!=h.iloc[k].s and l.iloc[k-1].s!=l.iloc[k].s
   list_records.append(dict(task=t,model=lab,K=k,high=int(h.iloc[:k].event.sum()),low=int(l.iloc[:k].event.sum())))
 rows.append(z)
save(rows,'03_screens.csv')
print(pd.DataFrame(rows)[['task','auc','auc_lo','auc_hi','ap','ap_lo','ap_hi','d12','d48']].round(3).to_string(index=False))

save(list_records,'psr_lists.csv')
dd=np.stack(delta_records)
assert dd.shape==(7,2,2001) and np.isfinite(dd).all()
with zipfile.ZipFile(CODE_ROOT.parent/'Supplementary_Data_1.zip') as z:
    for filename, table in [('31_screen_contrasts.csv',rows),('32_psr_lists.csv',list_records)]:
        ref=pd.read_csv(io.BytesIO(z.read('Supplementary_Data_1/tables/Fig6/'+filename)))
        pd.testing.assert_frame_equal(pd.DataFrame(table),ref,check_dtype=False,rtol=1e-8,atol=1e-9)
    with np.load(io.BytesIO(z.read('Supplementary_Data_1/draws/PSR_screen_differences.npz'))) as ref:
        np.testing.assert_array_equal([r['task'] for r in rows],ref['screens'])
        agree(dd[:,0,:],ref['delta_auc'])
        agree(dd[:,1,:],ref['delta_ap'])
print('Verified seven screen subsets, both ranking metrics and both ends of each list.')
