"""Reuse the locked Result 3 model, optimizer, seeds and epoch count. Only paths are changed."""
from ev import *
from concurrent.futures import ProcessPoolExecutor
import json,time
cnn=mod('cnn')
cnn.read=matrix
cnn.predfile=lambda t,y,k,f,c: P/f'{t}_{k}_{f}_{c}.npy'
cnn.FIT=E/'logs';cnn.FIT.mkdir(exist_ok=True)
def jobs(t):
    for k in range(5):
        yield (t,'bin',k,-1,'Full')
        for f in range(5):
            for arm in ['Matched','Purge']:yield (t,'bin',k,f,arm)
def collect(t):
    d=matrix(t); y=d['uy'];fold=d['fold']
    df=pd.DataFrame(dict(key=d['ku'],label=y,cluster=d['uc'],fold=fold,zone=d['zone'],count=d['count'],logit=d['lr']))
    for k in range(5):
        df['Full'+str(k)]=np.load(cnn.predfile(t,'bin',k,-1,'Full'))
        for c in ['Matched','Purge']:
            arr=np.full(len(y),np.nan)
            for f in range(5):arr[fold==f]=np.load(cnn.predfile(t,'bin',k,f,c))
            assert np.isfinite(arr).all()
            df[c+str(k)]=arr
    df.to_parquet(P/(t+'.parquet'),index=False)
if __name__=='__main__':
    start=time.time()
    with ProcessPoolExecutor(int(os.getenv('EV_WORKERS','6'))) as pool:
        for t in tasks():
            for j,v in enumerate(pool.map(cnn.run,jobs(t))):
                if j%10==0:print(t,j,v,round(time.time()-start),flush=True)
            collect(t);print('Finished',t,flush=True)
