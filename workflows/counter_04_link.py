"""Only here do we open the assay columns. Keep discrepant classifications intact."""
from risk import *
import openpyxl
assert sha(R/'11_scores_locked.parquet')==(R/'11_scores_locked.sha256').read_text().strip()
for row in tab(0).itertuples():assert sha(PUB/row.file)==row.sha256
frozen=pd.read_parquet(R/'11_scores_locked.parquet')
def subset(name):return frozen.loc[frozen.cohort==name].reset_index(drop=True)
s=pd.read_csv(PUB/'D3_48/TableS1.csv')
assert s.Sequence.str.strip().eq(s['CDR-H3']).all()
a=s[['NY','Experiment','On-target R3','Octet (strep + biot antigen)','ELISA','Experiment Result','Ground-truth labels',
     'Strength','Confident?','Unrelated targets prediction','Trastuzumab/Omalizumab Prediction']].copy()
a.columns=['id','target','R3','Octet','ELISA','experiment','author','strength','confident','published_other','published_pair']
a['key']=s['CDR-H3'].map(sid)
a=a.merge(subset('D3'),on=['id','key'],validate='one_to_one')
assert len(a)==a.id.nunique()==48
def event(z):return np.where(z=='Fc binder',1,np.where(z.str.startswith('anti-id'),0,np.nan))
a['event']=event(a.experiment);a['event_author']=event(a.author)
a['not_anti']=(~a.experiment.str.startswith('anti-id')).astype(int)
a['discordant']=a.experiment!=a.author
a['published']=(a.published_other=='Non-specific').astype(int)
a['paired_rule']=(a.published_pair=='Non-specific').astype(int)
a['question']=a.Octet.str.contains('?',regex=False)
a['assay_group']=np.where(a.ELISA.notna(),'Octet + ELISA','Octet only')
a['r3_rank']=a.groupby('target').R3.rank(ascending=False,method='min').astype(int)
assert a.discordant.sum()==5 and (a.loc[a.discordant,'experiment']=='no binding').all()
assert a.event.sum()==20 and a.event.count()==41
write(R,'12_D3_assays.csv',a)
write(R,'13_D3_disagreements.csv',a.loc[a.discordant|a.question,['id','target','Octet','ELISA','strength','confident','experiment','author','event','event_author','discordant','question']])
write(R,'14_D3_flow.csv',a.groupby(['target','experiment','author','assay_group'],dropna=False).agg(n=('id','size'),weak=('strength',lambda z:(z!='normal').sum()),confident=('confident','sum'),original_in_A=('any_in_A','sum')).reset_index())
folder=PUB/'D4_Kothiwal'
q=pd.read_csv(next(folder.glob('00Library*')),skiprows=2,header=None,usecols=[0,1,2,3,4,8],names=['id','source_target','HC','LC','seq','PSR'])
# A single human ROBO2N in the key; verify both spellings against the same count file.
ws=openpyxl.load_workbook(next(folder.glob('*.xlsx')),read_only=True,data_only=True).active
assert [r[1] for r in ws.values if r and r[0]=='ROBO2N']==['Human']
robo=pd.read_csv(folder/'hROBO2N_Test1_Lib31.csv',usecols=['CDR3'])
q['target']=q.source_target.replace({'hROBO2N':'ROBO2N'})
assert q.loc[q.target=='ROBO2N','id'].str.startswith('ROBO2N_').all()
assert set(q.LC)=={'VK4-1','VK1-39','VK3-15','VK3-20'}
dest=[]
for t,x in q.groupby('source_target'):
    dest.append(dict(source_target=t,target=x.target.iloc[0],n=len(x),robo_reference_overlap=x.seq.isin(robo.CDR3).sum() if 'ROBO' in t and '2N' in t else np.nan))
write(R,'15_D4_targets.csv',dest)
q['key']=q.seq.str[3:].map(sid);q['raw_key']=q.seq.map(sid)
b=q.drop(columns='seq').merge(subset('D4'),on=['id','key'],validate='one_to_one')
w=subset('D4_raw')[['id','key','length','cluster','risk']].rename(columns={i:'raw_'+i for i in ['key','length','cluster','risk']})
b=b.merge(w,on=['id','raw_key'],validate='one_to_one')
assert len(b)==486 and (b.raw_length-b.length==3).all()
assert b.PSR.value_counts().to_dict()=={'Pass':394,'Fail':88,'Medium':4}
b['event']=b.PSR.map({'Pass':0,'Fail':1})
b['sparse_length']=b.length_n_min<100
b['repeated_key']=b.key.duplicated(keep=False)
write(R,'16_D4_assays.csv',b)
groups=[]
for name in ['target','LC','length','dominant','sparse_length','source_target']:
    for key,g in b.groupby(name):
        groups.append(dict(by=name,level=key,n=len(g),unique_H3=g.key.nunique(),clusters=g.cluster.nunique(),fail=(g.PSR=='Fail').sum(),
          passed=(g.PSR=='Pass').sum(),medium=(g.PSR=='Medium').sum(),evaluable=g.event.count(),prevalence=g.event.mean(),median_score=g.risk.median()))
write(R,'17_D4_flow.csv',groups)
# Common compact table with missing instrument fields left blank by construction.
a['assay_label']=a.experiment;b['assay_label']=b.PSR
u=pd.concat([a,b],ignore_index=True)
u['origin']='published_assay';u['new_assay_status']='not_performed'
u['primary']=u.event.notna()
cols=['cohort','id','target','key','cluster','length','HC','LC','source_target','R3','Octet','ELISA','strength','confident','assay_label','author','discordant','question','primary','event','published_other','published_pair','any_in_A','all_length_support','risk','BSA_M4','TGFb_M4','BV_M4','raw_risk','origin','new_assay_status']
write(R,'TableS5.csv',u[cols])
for name,x in [('D3',a),('D4',b)]:
    x.to_parquet(R/f'{name}_analysis.parquet',index=False)
    print(name,'cross-target clusters',x.groupby('cluster').target.nunique().gt(1).sum())
    print(x.groupby('assay_label').risk.agg(['count','median','mean']).round(3))
    print(x.groupby('dominant').size())
print('D4',b.groupby('sparse_length').size(),b.loc[b.event.notna(),'cluster'].nunique())
