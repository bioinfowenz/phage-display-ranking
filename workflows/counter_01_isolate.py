"""Only identities and sequence columns from measured sets enter model inputs."""
from risk import *
import openpyxl
catalog=pd.read_csv(CODE_ROOT/'files.csv').set_index('file')
folder=PUB/'D4_Kothiwal'
source=PUB/'D1_Saksena/data.zip';code=PUB/'D1_Saksena/counterselection.zip'
d3p=PUB/'D3_48/TableS1.csv';d4p=next(folder.glob('00Library*'))
keyfile=next(folder.glob('*.xlsx'));robo=folder/'hROBO2N_Test1_Lib31.csv'
checks=[]
for p in [source,code,d3p,d4p,keyfile,robo]:
    name=str(p.relative_to(PUB));digest=sha(p)
    assert digest==catalog.loc[name,'sha256']
    checks.append(dict(file=name,sha256=digest,bytes=p.stat().st_size))
write(R,'00_inputs.csv',checks)
d3=pd.read_csv(d3p,usecols=['NY','CDR-H3']).rename(columns={'NY':'id','CDR-H3':'seq'})
d4=pd.read_csv(d4p,header=None,skiprows=2,usecols=[0,4],names=['id','seq'])
assert len(d3)==48 and len(d4)==486 and d4.seq.nunique()==485
ws=openpyxl.load_workbook(keyfile,read_only=True,data_only=True).active
vh=next(r[1] for r in ws.values if r and r[0]=='VH1-69')
assert 'CARX' in vh and 'WGQ' in vh and d4.seq.str.startswith('CAR').all()
# The archived R1 extractor removes the upstream YCAR and downstream WGQ motifs.
from Bio.Seq import Seq
import re
extractor=(CODE_ROOT/'read_counts.py').read_text()
assert [str(Seq(m).translate()) for m in re.search("head=b'([ACGT]+)';tail=b'([ACGT]+)'",extractor).groups()]==['YCAR','WGQ']
cases=[]
for name,ids,sq in [('D3',d3.id,d3.seq),('D4',d4.id,d4.seq.str[3:]),('D4_raw',d4.id,d4.seq)]:
    cl=components(sq)
    for i,s in zip(ids,sq):
        assert set(s)<=AA and 0<len(s)<=20
        cases.append(dict(cohort=name,id=i,key=sid(s),cluster=sid(cl[s]),length=len(s),seq=s))
case=pd.DataFrame(cases)
hold=set(case.seq)
with zipfile.ZipFile(source) as z:
    assert d3p.read_bytes()==z.read('data/TableS1.csv')
    src={t:clean(d1(z,n)) for t,n in zip(TASK,['bsa_a','tgfb_a','bv'])}
    guard=set().union(*src.values(),clean(d1(z,'bsa_b')),clean(d1(z,'tgfb_b')))
    stem='data/regression/tzumab_omzumab_multitask/'
    for f in ['data.tsv','test.tsv','data.tsv.shuffled']:
        pool={r.split()[-1].strip('J') for r in z.read(stem+f).decode().splitlines()}
        case['multi_'+f.replace('.','_')]=case.seq.isin(pool)
components_all=components(hold|guard);out={components_all[s] for s in hold}
remove={s for s in guard if components_all[s] in out}
case['isolation_group']=[sid(components_all[s])for s in case.seq]
print('isolated',len(remove),'of',len(guard),flush=True)
audit=[];folds=[];drop=[]
for t,a in src.items():
    case[t+'_in_A']=case.seq.isin(a)
    seq=sorted(set(a)-remove);blocked=set(a)&remove
    assert len(set(seq)&hold)==0 and all(components_all[s] not in out for s in seq)
    assert not any(h1(seq,hold).values())
    for s in sorted(blocked):
        drop.append(dict(task=t,key=sid(s),exact=s in hold,cluster=sid(components_all[s])))
    y=np.array([a[s]for s in seq]);cl=components(seq);g=np.array([sid(cl[s]) for s in seq])
    fold=split5(g,y)
    assert pd.DataFrame(dict(c=g,f=fold)).groupby('c').f.nunique().max()==1
    lens=Counter(map(len,seq));case[t+'_length_n']=case.length.map(lens).fillna(0).astype(int)
    audit.append(dict(task=t,original=len(a),direct_D3=len(set(a)&set(d3.seq)),direct_D4=len(set(a)&(hold-set(d3.seq))),
        removed=len(blocked),train=len(seq),train_pos=y.sum(),clusters=len(set(g)),largest=max(Counter(g).values()),
        held_matches=len(set(seq)&hold),held_H1=0))
    for j in range(5):
        ix=fold==j
        folds.append(dict(task=t,fold=j,valid=ix.sum(),pos=y[ix].sum(),clusters=len(set(g[ix])),train=(~ix).sum()))
    np.savez_compressed(MAT/(t+'.npz'),x=encode(seq),y=y,fold=fold,g=g,key=np.array([sid(s)for s in seq]))
    print(audit[-1],flush=True)
case['any_in_A']=case[[t+'_in_A' for t in TASK]].any(axis=1)
case['all_length_support']=case[[t+'_length_n' for t in TASK]].min(axis=1)>0
assert case.query("cohort=='D3'").any_in_A.sum()==25
np.savez_compressed(MAT/'holdout.npz',x=encode(case.seq.tolist()),key=case.key.to_numpy(dtype='U20'))
write(R,'01_separation.csv',audit);write(R,'02_fold_counts.csv',folds)
write(R,'03_boundary_membership.csv',case.drop(columns='seq'))
write(R,'04_removed.csv',drop)
print(case.groupby('cohort')[['any_in_A','multi_data_tsv','multi_test_tsv','multi_data_tsv_shuffled','all_length_support']].sum().to_string())
