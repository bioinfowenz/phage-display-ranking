"""Predefined paired benchmark, CPU. Only the training arm and training labels are supplied to the optimizer."""
import os
for env in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]:os.environ[env]="1"
from common import *
import time,json,functools,concurrent.futures as futures
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1=nn.Linear(20*3,32);self.c2=nn.Linear(32*3,32)
        self.out=nn.Sequential(nn.Dropout(.2),nn.Linear(32,1))
    @staticmethod
    def conv(x,layer,mask):
        # stride-one width-3 shared kernel, zero padding. Last dimension = features.
        n,l,c=x.shape
        z=F.pad(x,(0,0,1,1))
        z=z.as_strided((n,l,3*c),((l+2)*c,c,1))
        return F.relu(layer(z))*mask
    def forward(self,x,mask):
        h=self.conv(x,self.c1,mask)
        h=self.conv(h,self.c2,mask)
        return self.out(h.amax(dim=1)).flatten()
def features(z):
    v=torch.tensor(z,dtype=torch.long)
    return F.one_hot(v,21)[:,:,1:].to(torch.float32).contiguous(),(v!=0).float().unsqueeze(2)
@functools.lru_cache(maxsize=1)
def tensors(t):
    d=read(t);return d,features(d['a']),features(d['u'])
def predict(net,X,idx):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(X[0][b],X[1][b])for b in idx.split(512)])
def run(job):
    t,y,k,f,c=job
    p=predfile(*job);log=FIT/(p.stem+'.json')
    if '--resume' in sys.argv and p.exists()and log.exists():return 'cached '+p.stem
    start=time.time();d,A,U=tensors(t)
    seed=SEEDS[k];torch.manual_seed(seed);net=CNN()
    tune=c.startswith('Inner')
    arm=c.replace('Inner','')
    keep=train(d,f,arm,k);test=np.flatnonzero(d['fold']==f) if f>=0 else np.arange(len(d['u']))
    if f<0:assert arm=='Full'
    val=np.zeros(len(keep),bool)
    if tune or t=='TGFb':
        safe=(d['purge']!=f)&train(d,f,'Matched',k) if tune else d['purge']<0
        groups=np.unique(d['ac'][safe]);rng=np.random.default_rng(7601+max(f,0))
        val=np.isin(d['ac'],rng.choice(groups,len(groups)//10,replace=False))
        assert np.all(safe[val]) and np.all(keep[val])
        keep=keep&~val
    index=torch.from_numpy(np.flatnonzero(keep));vid=torch.from_numpy(np.flatnonzero(val))
    target=torch.tensor(d['ay'] if y=='bin' else d['ar'],dtype=torch.float32)
    optimizer=torch.optim.Adam(net.parameters(),lr=.001,foreach=False)
    criterion=nn.BCEWithLogitsLoss() if y=='bin' else nn.HuberLoss()
    hist=[];best=np.inf;epoch_best=None;g=torch.Generator().manual_seed(seed)
    for ep in range(1,(12 if tune else EPOCHS)+1):
        net.train();acc=0.
        for b in index[torch.randperm(len(index),generator=g)].split(128):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(net(A[0][b],A[1][b]),target[b])
            loss.backward();optimizer.step();acc+=loss.item()*len(b)
        record={'epoch':ep,'loss':acc/len(index)}
        if len(vid):
            v=predict(net,A,vid);vl=criterion(v,target[vid]).item();record['validation_loss']=vl
            if tune and vl<best:
                from copy import deepcopy
                best=vl;state=deepcopy(net.state_dict());epoch_best=ep
        hist.append(record)
    if tune:net.load_state_dict(state)
    score=predict(net,U,torch.tensor(test))
    if y=='bin':score=score.sigmoid()
    assert torch.isfinite(score).all()
    meta=dict(task=t,endpoint=y,seed=seed,fold=f,arm=c,train=int(keep.sum()),n_val=int(val.sum()),n_test=len(test),epoch=epoch_best or EPOCHS,history=hist)
    if t=='TGFb':
        sp=predict(net,A,vid).sigmoid().numpy()
        cut=float(np.quantile(sp[d['ay'][val]==0],.95,method='higher'))
        meta.update(threshold=cut,neg_val=int((d['ay'][val]==0).sum()),falsepos_val=int(((sp>cut)&(d['ay'][val]==0)).sum()))
    np.save(p,score.numpy());log.write_text(json.dumps(meta))
    return p.stem+' %.1fs'%(time.time()-start)
