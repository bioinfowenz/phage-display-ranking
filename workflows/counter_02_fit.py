"""Use only the three isolated training matrices. Save OOF scores and frozen full fits."""
from risk import *
import importlib,torch,time,functools,concurrent.futures as futures
from sklearn.linear_model import LogisticRegression
base=importlib.import_module('cnn')
torch.set_num_threads(1)
@functools.lru_cache(maxsize=1)
def inp(t):
    d=mat(t);return d,base.features(d['x'])
def fit(job):
    t,f,j=job;r=OOF/f'{t}_{f}_{j}.npz';p=FIT/f'{t}_{j}.pt'
    t0=time.time();d,x=inp(t)
    tr=np.flatnonzero(d['fold']!=f);test=np.flatnonzero(d['fold']==f)
    target=torch.tensor(d['y'],dtype=torch.float32)
    seed=SEEDS[j];torch.manual_seed(seed);net=base.CNN()
    optimizer=torch.optim.Adam(net.parameters(),lr=.001,foreach=False)
    criterion=torch.nn.BCEWithLogitsLoss()
    index=torch.tensor(tr);g=torch.Generator().manual_seed(seed);losses=[]
    for ep in range(EPOCHS):
        net.train();loss_sum=0.
        for b in index[torch.randperm(len(index),generator=g)].split(128):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(net(x[0][b],x[1][b]),target[b])
            loss.backward();optimizer.step();loss_sum+=loss.item()*len(b)
        losses.append(loss_sum/len(index))
    if f<0:
        torch.save(net.state_dict(),p);score=np.array([])
    else:
        score=base.predict(net,x,torch.tensor(test)).sigmoid().numpy()
    assert np.isfinite(score).all() and np.isfinite(losses).all()
    np.savez_compressed(r,index=test,pred=score,loss=losses,seed=seed,ntrain=len(tr))
    return f'{r.name} {time.time()-t0:.1f}s'
def simple(t,kind):
    d=mat(t);x=features(d['x'],kind);oof=np.full(len(x),np.nan)
    for f in [0,1,2,3,4,-1]:
        tr=d['fold']!=f
        model=LogisticRegression(C=1.,solver='liblinear',tol=1e-6,max_iter=1000,random_state=SEEDS[0]).fit(x[tr],d['y'][tr])
        assert model.n_iter_[0]<1000
        if f==-1:np.savez(FIT/f'{t}_{kind}.npz',coef=model.coef_[0],intercept=model.intercept_[0])
        else:oof[~tr]=model.predict_proba(x[~tr])[:,1]
    assert np.isfinite(oof).all()
    np.save(OOF/f'{t}_{kind}.npy',oof)
if __name__=='__main__':
    jobs=[(t,f,j) for t in TASK for f in [-1,0,1,2,3,4] for j in range(5)]
    with futures.ProcessPoolExecutor(max_workers=int(os.getenv('R5_WORKERS','6'))) as pool:
        work=[pool.submit(fit,i) for i in jobs]
        for t in TASK:
            for kind in FORM[1:]:simple(t,kind)
        for i,f in enumerate(futures.as_completed(work)):print(i+1,f.result(),flush=True)
