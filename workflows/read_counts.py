"""Recount the 10 core FASTQs; exact and bounded-substitution calls reported separately."""
import sys,gzip,regex,os,json,zlib,concurrent.futures
from pathlib import Path

from study import *
from Bio.Data.CodonTable import standard_dna_table
from functools import lru_cache
MAP={'BSA_A2':'7585','BSA_A3':'7586','BSA_B2':'7053','BSA_B3':'7588','TGFb_A2':'7049','TGFb_A3':'7055','TGFb_B2':'7052','TGFb_B3':'7058','Mock_A2':'7048','Mock_A3':'7054'}
SRC=PUB/'D1_Saksena/core'
cache=OUT/'counts'
cache.mkdir(exist_ok=True)
head=b'TATTGCGCGCGT';tail=b'TGGGGTCAA'
LH=regex.compile(b'('+head+b'){s<=3}',regex.BESTMATCH)
RT=regex.compile(b'('+tail+b'){s<=3}',regex.BESTMATCH)
codon={k.encode():v for k,v in standard_dna_table.forward_table.items()}
@lru_cache(maxsize=200000)
def translation(dna):
    try:return ''.join(codon[dna[i:i+3]] for i in range(0,len(dna),3))
    except KeyError:return None
def analyse(item):
    name,gri=item
    p=next(SRC.glob('GRI'+gri+'_*.fastq.gz'))
    catalog=pd.read_csv(CODE_ROOT/'files.csv').set_index('file')
    row=catalog.loc[str(p.relative_to(PUB))]
    crc=dict(crc=int(row.expected,16),size=row.bytes)
    with p.open('rb')as f:
        cc=0
        for bb in iter(lambda:f.read(2**20),b''):cc=zlib.crc32(bb,cc)
    assert cc==crc['crc'] and p.stat().st_size==crc['size']
    counts=Counter();n=Counter();depth=Counter()
    with gzip.open(p,'rb')as f:
        for hd in f:
            s=f.readline().strip();plus=f.readline();q=f.readline().strip()
            if not hd.startswith(b'@') or not plus.startswith(b'+') or len(s)!=len(q):raise ValueError(p)
            n['reads']+=1
            i=s.find(head,0,27)
            exactH=i>=0
            if not exactH:
                l=LH.search(s,0,27)
                if l is None:n['head_fail']+=1;continue
                i=l.start()
            i+=len(head)
            j=s.find(tail,i+9,i+69)
            exactT=j>=0
            if not exactT:
                r=RT.search(s,i+9,i+69)
                if r is None:n['tail_fail']+=1;continue
                j=r.start()
            if (j-i)%3:n['out_of_frame']+=1;continue
            dna=s[i:j]; aa=translation(dna)
            if aa is None:n['ambiguous_stop']+=1;continue
            exact=exactH and exactT
            high=min(q[i:j])>=53
            n['usable']+=1;n['exact']+=int(exact);n['q20']+=int(high)
            counts[(aa,dna,int(exact),int(high))]+=1
            depth[len(aa)]+=1
    n['unique_dna']=len({k[1] for k in counts})
    n['unique_aa']=len({k[0] for k in counts})
    ct=pd.DataFrame(((aa,hashlib.sha256(dna).hexdigest()[:20],ex,hq,c) for (aa,dna,ex,hq),c in counts.items()),columns=['aa','dna_key','exact_flanks','minQ20','reads'])
    ct.to_parquet(cache/(name+'_DNA.parquet'),index=False,compression='zstd')
    del ct
    # DNA codes used only to calculate synonymous support, not published as raw strings.
    grouped={};dna_counts=Counter()
    for (aa,dna,exact,high),v in counts.items():
        if aa not in grouped:grouped[aa]=[0,0,0,0,set(),set()]
        dna_counts[aa,dna]+=v
        a=grouped[aa]
        a[0]+=v;a[1]+=v*exact;a[2]+=v*high;a[3]+=v*exact*high
        a[4].add(dna)
        if high:a[5].add(dna)
    df=pd.DataFrame(((k,*v[:4],len(v[4]),len(v[5])) for k,v in grouped.items()),columns=['aa','reads','exact','q20','strict','n_dna','n_dna_q20'])
    best={}
    for (k,dna),n1 in dna_counts.items():
        if k not in best or (n1,dna)>best[k]:best[k]=(n1,dna)
    df['modal_dna']=[best[k][1]for k in df.aa]
    df['modal_reads']=[best[k][0]for k in df.aa]
    df.sort_values('aa').to_parquet(cache/(name+'.parquet'),index=False,compression='zstd')
    assert n['reads']==sum(n[k]for k in ['head_fail','tail_fail','out_of_frame','ambiguous_stop','usable'])
    r=dict(sample=name,GRI=gri,file=p.name,zip_crc32=f'{cc:08x}',**dict(n),usable_fraction=n['usable']/n['reads'],exact_fraction=n['exact']/n['reads'],q20_fraction=n['q20']/n['usable'])
    print(name,n['reads'],n['usable'],n['unique_aa'],flush=True)
    (cache/(name+'.json')).write_text(json.dumps(r,indent=2))
    return r
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(4) as ex: rows=list(ex.map(analyse,MAP.items()))
    write(OUT,'09_read_QC.csv',pd.DataFrame(rows).fillna(0))
