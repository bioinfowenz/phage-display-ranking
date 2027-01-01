"""Temporal disjoint source analysis. Do not reinstate early exact matches after filtering."""
from ev import *
from sklearn.linear_model import LogisticRegression
import splits as pre
d=tables()
# The unfiltered published count table defines the denominators.
assert d.sequence.is_unique and len(d)==118129
d['seq']=d.sequence.str.extract(PAT)[0]

g=d.groupby('seq').sum(numeric_only=True)
sets,bv,d3,d4,tr=load()
old=set(bv).union(*(set(t) for q in sets.values() for t in q))
hold=d3|d4|tr
sources=[]; depth=[]; audit=[]; folds=[]; checks=[]; side=[]
for name,raw in [('D6',d.seq)]:
    ss=set(raw.dropna())
    sources.append(dict(source=name,input_rows=len(raw),eligible_rows=raw.notna().sum(),keys=len(ss),
           D1D2_exact=len(ss&old),D3D4_exact=len(ss&hold),D1D2_h1=len(h1(old,ss-old))))
emit('01_sources',sources)
def counts(letters):
    rr=[]; precols=['Mother-'+x for x in letters]
    postcols=[[f'IL-6_WT-{i}-{x}' for x in letters] for i in range(1,4)]
    # Labels and membership use only columns on the assigned side.
    for k in precols+sum(postcols,[]):
        depth.append(dict(side=letters,sample=k,all_reads=d[k].sum(),anchored_reads=g[k].sum()))
    m=g[precols].sum(axis=1);md=d[precols].sum().sum()
    for post in postcols:
        rr.append(g[post].sum(axis=1)*md>m*d[post].sum().sum())
    z=sum(postcols,[]);q=g[z].sum(axis=1);qd=d[z].sum().sum()
    w=pd.DataFrame(dict(total=m+q,pre=m,y=(q*md>m*qd).astype(int),vote=(sum(r.astype(int) for r in rr)>=2).astype(int)))
    return w[w.total>0]
a0,b0=counts('abcdefgh'),counts('ijkl')
# Restrict the VHH temporal benchmark to standard-length loops compatible with original padding.
elig=[]
for df,name in [(a0,'early'),(b0,'late')]:
    for length,subset in df.groupby(df.index.str.len()):
        elig.append(dict(source=name,length=length,n=len(subset),positive=subset.y.sum(),in_analysis=10<=length<=20))
emit('02_lengths',elig)
a0,b0=[x[x.index.str.len()>=10] for x in (a0,b0)]
emit('02_depth',depth)
def assignment(t,r,s,kind,filtering='all',endpoint='y',origin=None):
    global parent_fold
    exact=set(s.index)&set(r.index)
    def keep(x):
        if filtering=='support5': return x.total>=5
        if filtering=='input':return x.pre>0
        return x.total>0
    a=r.loc[keep(r),endpoint].sort_index()
    u=s.loc[keep(s)&~s.index.isin(r.index),endpoint].sort_index()
    drop=exclude(set(a.index)|set(u.index),hold)
    a=a[~a.index.isin(drop)];u=u[~u.index.isin(drop)]
    assert not set(a.index)&set(u.index)
    seq=list(a.index);test=list(u.index)
    cc=components(seq+test);_,idx=np.unique([cc[x] for x in seq+test],return_inverse=True)
    ac=idx[:len(seq)];uc=idx[len(seq):]
    ay=a.to_numpy(int);uy=u.to_numpy(int)
    n=h1(seq,test);nn=np.array([n[z] for z in test])
    zone=np.where(nn>0,'N',np.where(np.isin(uc,ac),'I','D'))
    ka=np.array(list(map(sid,seq)));ku=np.array(list(map(sid,test)))
    meta=dict(task=t,design=kind,rawA=len(r),rawB=len(s),common=len(exact),
        blocked=int((keep(s)&s.index.isin(r.index)).sum()),holdout=len(drop),A=len(a),Apos=ay.sum(),U=len(u),Upos=uy.sum(),
        N=len(n),Npos=uy[nn>0].sum(),Fpos=uy[nn==0].sum(),indirect=sum(zone=='I'),
        clusters=len(np.unique(uc)),max_cluster=int(np.bincount(uc).max(initial=0)),coverage=len(n)/max(len(u),1))
    audit.append(meta)
    print(meta,flush=True)
    if len(n)<5 or len(np.unique(uc[nn>0]))<5 or len(set(uy))!=2 or len(set(ay))!=2:
        meta['status']='insufficient';return
    if origin:
        fold=parent_fold.loc[ku].to_numpy()
    elif t=='Blind':
        uniq,rev=np.unique(uc,return_inverse=True)
        fold=np.random.default_rng(20261221).permutation(len(uniq))[rev]%5
    else:fold=pre.partition(uc,zone,uy,ac,ay)
    if t=="Temporal":parent_fold=pd.Series(fold,index=ku)
    owner=np.full(max(idx)+1,-1);owner[uc]=fold
    assert np.array_equal(owner[uc],fold)
    purge=owner[ac];L=np.array(list(map(len,seq)))
    masks=np.zeros((5,5,len(a)),bool);local=[]
    for f in range(5):
        sel=fold==f;bad=purge==f
        assert not np.intersect1d(ac[~bad],uc[sel]).size
        folds.append(dict(task=t,fold=f,n=sel.sum(),clusters=len(set(uc[sel])),purge=bad.sum(),
            **{x+str(y):int(sum(sel&(np.where(nn>0,'N','F')==x)&(uy==y))) for x in 'NF' for y in [0,1]}))
        if len(set(uy[sel]))!=2 or not bad.any():
            meta['status']='fold_support';return
        for k,seed in enumerate(SEEDS):
            ref=np.bincount(2*L[bad]+ay[bad],minlength=42)
            for retry in range(4):
                rng=np.random.default_rng(seed+100*f+(5000 if t=='Blind' else 0)+retry*100000)
                mask=pre.groupmatch(ac,ay,L,bad,rng)
                if mask.sum()==bad.sum():break
            got=np.bincount(2*L[mask]+ay[mask],minlength=42)
            if not np.array_equal(got,ref):
                meta['status']='unmatched'
                print('unmatched',t,f,k,ref-got,flush=True);return
            assert not np.any(mask&bad) and not np.intersect1d(ac[mask],ac[~mask]).size
            masks[f,k]=mask
            local.append(dict(task=t,fold=f,seed=seed,purge=bad.sum(),matched=mask.sum(),remaining=len(a)-bad.sum(),
                joint_L1=np.abs(got-ref).sum(),related_removed=int(sum(bad&mask)),retry=retry))
    checks.extend(local);meta['status']='fit'
    X,Y=encode(seq),encode(test)
    model=LogisticRegression(C=1.,solver='liblinear',max_iter=500,tol=1e-6,random_state=SEED).fit(pre.feats(X),ay)
    lr=model.predict_proba(pre.feats(Y))[:,1]
    np.savez_compressed(I/(t+'.npz'),a=X,u=Y,ka=ka,ku=ku,ay=ay,uy=uy,ac=ac,uc=uc,zone=zone,fold=fold,purge=purge,
          deletions=masks,count=nn,lr=lr,test_support=s.loc[test,'total'].values,train_support=r.loc[seq,'total'].values)
    if t=='Temporal':
        emit('02_test_support',pd.DataFrame(dict(key=ku,mother=s.loc[test,'pre'].values,total=s.loc[test,'total'].values)))
    side.append(pd.DataFrame(dict(task=t,key=ku,fold=fold,cluster=uc,zone=zone,label=uy,count=nn)))
assignment('Temporal',a0,b0,'D6 visits 1-2 to 3-4')
assignment('Support5',a0,b0,'D6 both sides 5+','support5',origin='Temporal')
assignment('Pre1',a0,b0,'D6 mother count positive','input',origin='Temporal')
aa,bb=[x[x.index.str.len()<=18] for x in (a0,b0)]
assignment('Range18',aa,bb,'D6 10-18',origin='Temporal')
assignment('Range18Support5',aa,bb,'D6 10-18 support5','support5',origin='Temporal')
assignment('Range18Pre1',aa,bb,'D6 10-18 input','input',origin='Temporal')
emit('03_eligibility',audit);emit('04_folds',folds);emit('05_balance',checks)
write(E,'06_membership.csv.gz',pd.concat(side))
print('FIT',tasks())
