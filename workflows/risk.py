"""Result 5 shared paths and the predeclared scoring conventions."""
from pathlib import Path
import sys,os,json,hashlib


from study import *
from common import encode,SEEDS,EPOCHS
from scipy.special import expit,logit
R=ROOT/'counter'
MAT=R/'inputs';FIT=R/'fits';OOF=R/'oof'
for p in [MAT,FIT,OOF]:p.mkdir(parents=True,exist_ok=True)
TASK=['BSA','TGFb','BV']
FORM=['M4','length','composition']
BS=2000
def tab(n):
    return pd.read_csv(next(R.glob(f'{n:02d}_*.csv*')))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mat(t):
    with np.load(MAT/(t+'.npz'),allow_pickle=False) as f:return {k:f[k] for k in f.files}
def logodds(p):return logit(np.clip(p,1.e-6,1-1.e-6))
def features(x,kind):
    lengths=(x>0).sum(1)
    z=np.eye(21)[lengths]
    if kind=='length':return z
    return np.column_stack([z,np.eye(21)[x][:,:,1:].sum(1)/lengths[:,None]])
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def split5(group,y):
    # Greedy balance of the two class counts. Whole components never split.
    _,gi=np.unique(group,return_inverse=True)
    counts=np.bincount(gi*2+y,minlength=2*(gi.max()+1)).reshape(-1,2)
    denom=counts.sum(0)**2;balance=np.zeros((5,2));choice=np.zeros(len(counts),int)
    for i in np.argsort(-counts.sum(1),kind='stable'):
        f=np.argmin((balance*counts[i]/denom).sum(1))
        choice[i]=f;balance[f]+=counts[i]
    assert balance.min()>0
    return choice[gi]
