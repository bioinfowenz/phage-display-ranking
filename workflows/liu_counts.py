"""Read-only audit. Project strict rule on the four E1 R2/R3 files; check the assignment against both published columns."""
import sys,gzip,hashlib,importlib,concurrent.futures as cf
from pathlib import Path

from common import *
ext=importlib.import_module('read_counts')
qc=RES/'qc'
qc.mkdir(exist_ok=True)
names={49:'E1_R2',61:'E1_R3',47:'E1_R2_rep',48:'E1_R3_rep'}
def count(i):
    run='SRR77264'+str(i)
    f='D2_Liu/FASTQ/'+run+'.fastq.gz'
    p=PUB/f
    catalog=pd.read_csv(CODE_ROOT/'files.csv').set_index('file')
    t=pd.read_csv(CODE_ROOT/'runs.csv').set_index('run_accession')
    assert t.loc[run,'experiment_title'].split(': ')[-1]==names[i]
    with p.open('rb') as h: sha=hashlib.file_digest(h,'sha256').hexdigest()
    assert sha==catalog.loc[f,'sha256']
    out=defaultdict(lambda:[0,0,0]);n=Counter()
    with gzip.open(p,'rb') as reader:
        for header in reader:
            s=reader.readline().rstrip();sep=reader.readline();q=reader.readline().rstrip()
            assert len(q)==len(s) and sep.startswith(b'+') and header.startswith(b'@')
            n['total']+=1;n['max_length']=max(len(s),n['max_length'])
            a=s.find(ext.head,0,27)
            if a<0:continue
            a+=len(ext.head);b=s.find(ext.tail,a+9,a+69)
            if b<0 or (b-a)%3:continue
            seq=ext.translation(s[a:b])
            if seq is None:continue
            m=min(q[a:b])-33
            row=out[seq];row[0]+=1;row[1]+=m>=20;row[2]+=m>=30
            n['exact']+=1;n['strict']+=m>=20;n['strict30']+=m>=30
    df=pd.DataFrame([(sid(s),*v)for s,v in out.items()],columns=['key','exact','strict','q30'])
    assert df.key.is_unique
    df.to_parquet(qc/(run+'.parquet'),index=False)
    return dict(run=run,sample=names[i],sha256=sha,unique=len(df),**n)
if __name__=='__main__':
    with cf.ProcessPoolExecutor(4) as pool:rows=list(pool.map(count,names))
    write(qc,'01_D2_fastq.csv',rows);print(pd.DataFrame(rows).to_string(index=False))
    a=load()[0]['Ranibizumab']
    checks=[]
    for i,j in [(49,61),(47,48)]:
        p,q=[pd.read_parquet(qc/f'SRR77264{k}.parquet').set_index('key') for k in (i,j)]
        for side,col in zip(['A','B'],a):
            df=pd.Series({sid(seq):v for seq,v in col.items()},dtype=float)
            for field in ['exact','strict','q30']:
                c2=p[field].reindex(df.index,fill_value=0);c3=q[field].reindex(df.index,fill_value=0)
                ok=(c2>0)&(c3>0)
                raw=np.log(c3[ok]/c2[ok]);v=df[ok]
                checks.append(dict(family=names[i],side=side,field=field,n=len(df),r2=(c2>0).sum(),r3=(c3>0).sum(),both=ok.sum(),any=((c2+c3)>0).sum(),rho=raw.corr(v,'spearman'),sign_agree=((raw>0)==(v>0)).mean(),offset=np.median(v-raw)))
    write(qc,'02_D2_mapping.csv',checks)
    print(pd.DataFrame(checks).round(4).to_string(index=False))
