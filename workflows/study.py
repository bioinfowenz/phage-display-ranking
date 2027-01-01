from pathlib import Path
import sys

import os,io,csv,zipfile,hashlib, itertools
from collections import Counter,defaultdict
import pandas as pd
import numpy as np
from scipy import stats
CODE_ROOT=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('PHAGE_WORK','work/extended')).resolve()
PUB=Path(os.environ['PHAGE_PUBLIC']).resolve()
OUT=ROOT/'reads'
RES=ROOT/'liu'
for folder in (OUT,RES):folder.mkdir(exist_ok=True,parents=True)
SEED=261221
AA=set('ACDEFGHIKLMNPQRSTVWY')
TASKS=['BSA','TGFb','Ranibizumab']
def sid(s):
    return hashlib.sha256(s.encode()).hexdigest()[:20]
def write(out,name,rows):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(out/name,index=False,float_format='%.10g',encoding='utf-8-sig',na_rep='NA',compression='infer')
def d1(z,key):
    stem=f'data/classification/{key}/data.'
    s=z.read(stem+'tsv').decode().splitlines()
    y=z.read(stem+'target').decode().splitlines()
    assert len(s)==len(y)==len(set(s)) and set(y)=={'1\t0','0\t1'}
    return dict(zip(s,[int(i[0]) for i in y]))
def load():
    with zipfile.ZipFile(PUB/'D1_Saksena/data.zip') as z:
        assert z.read('data/TableS1.csv')==(PUB/'D3_48/TableS1.csv').read_bytes()
        sets={task:[d1(z,task.lower()+'_'+i) for i in 'ab']for task in TASKS[:2]}
        bv=d1(z,'bv')
    with (PUB/'D2_Liu/R2R3_enrichment_replicates_I_II.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))
    assert rows[0][1:]==['log(R3/R2) replicate 2','log(R3/R2) replicate 1']
    assert len(rows)-1==len({r[0]for r in rows[1:]})
    sets[TASKS[-1]]=[{r[0]:float(r[i])for r in rows[1:]if r[i]}for i in (2,1)]
    d3=set(pd.read_csv(PUB/'D3_48/TableS1.csv')['CDR-H3'].str.strip())
    with next((PUB/'D4_Kothiwal').glob('00Library*')).open(encoding='utf-8-sig') as f:d4={r[4].strip() for r in list(csv.reader(f))[2:]}
    assert len(d3)==48 and len(d4)==485 and all(s.startswith('CAR')for s in d4)
    # Retain both possible representations of D4 as an intentionally conservative exclusion.
    return sets,bv,d3,d4,{s[3:]for s in d4}
def clean(d):return {s:v for s,v in d.items()if set(s)<=AA and np.isfinite(v)}
def components(seqs):
    keys=sorted(set(seqs))
    parent={s:s for s in keys}
    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for j in range(max(map(len,keys))):
        hits={}
        for s in keys:
            if j>=len(s):continue
            t=s[:j]+s[j+1:]
            if t in hits:
                i,k=root(s),root(hits[t])
                if i!=k:parent[max(i,k)]=min(i,k)
            else:hits[t]=s
    return {s:root(s)for s in keys}
def exclude(seq,hold):
    group=components(set(seq)|hold)
    blocked={group[x]for x in hold}
    return {s for s in seq if group[s] in blocked}
def h1(ref,test):
    # Exact matches should have been excluded before this operation.
    near=Counter()
    for j in range(max(map(len,ref),default=0)):
        pool=Counter(s[:j]+s[j+1:] for s in ref if len(s)>j)
        for s in test:
            if len(s)>j:
                n=pool.get(s[:j]+s[j+1:],0)
                if n:near[s]+=n
    return near
def analysis_sets():
    data,bv,d3,d4,tr=load()
    hold=d3|d4|tr
    for task,(a,b) in data.items():
        a1,b1=clean(a),clean(b)
        union=set(a1)|set(b1)
        rm=exclude(union,hold)
        left=[{s:v for s,v in d.items()if s not in rm}for d in (a1,b1)]
        yield task,a,b,a1,b1,*left
def confusion(y,h):
    return np.bincount(2*np.asarray(y,dtype=int)+np.asarray(h,dtype=int),minlength=4)
