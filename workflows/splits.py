"""Freeze five disjoint U folds, deletion masks and pre-training balance diagnostics."""
from common import *
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedGroupKFold
import json
def partition(cl,flags,y,ac,ay):
    ids,ix=np.unique(cl,return_inverse=True);m=len(ids)
    # 6 counts, then 2 counts of associated training rows, balanced at the component level.
    z=np.zeros((m,8))
    for j,g in enumerate(['N','I','D']):
        for lab in [0,1]:z[:,2*j+lab]=np.bincount(ix,weights=(flags==g)&(y==lab),minlength=m)
    for lab in [0,1]:z[:,6+lab]=np.bincount(ac[ay==lab],minlength=max(ac.max(),ids.max())+1)[ids]
    z=z/np.maximum(z.sum(0)/5,3)
    z[:,2:4]*=.38;z[:,6:]*=.72
    order=np.argsort(-(z*z).sum(1),kind='stable');sums=np.zeros((5,8));b=np.zeros(m,int)
    for i in order:
        j=np.argmin(sums@z[i]);b[i]=j;sums[j]+=z[i]
    return b[ix]
def matched(idx,bad,cols,rng):
    # Without replacement. Fall back from the finest joint stratum, dropping the last field first.
    remove=np.zeros(len(idx),bool);avail=~bad;needs=bad.copy()
    for l in range(len(cols),-1,-1):
        code=np.zeros(len(idx),int)
        for v in cols[:l]:code=code*(int(max(v))+1)+v
        for group in np.unique(code[needs]):
            dest=np.flatnonzero(needs&(code==group));pool=np.flatnonzero(avail&(code==group))
            n=min(len(dest),len(pool))
            if n==0:continue
            use=rng.choice(pool,n,replace=False)
            remove[use]=True;avail[use]=False;needs[rng.choice(dest,n,replace=False)]=False
        if not needs.any():break
    assert remove.sum()==bad.sum() and not (remove&bad).any()
    return remove
def groupmatch(ac,ay,L,bad,rng):
    # Greedy whole-component subtraction constrained by the length / class budgets.
    nc=ac.max()+1;nums=np.bincount(ac);p=np.bincount(ac,weights=ay).astype(int)
    used=np.zeros(nc,bool);illegal=np.bincount(ac,weights=bad)>0
    ln=np.zeros(nc,int);ln[ac]=L
    need=np.bincount(L[bad]*2+ay[bad],minlength=42).reshape(21,2)
    order=np.flatnonzero(~illegal&(nums>0)&(need.sum(1)[ln]>0))
    # Randomized prioritization of larger units; no cluster can be cut here.
    order=order[np.argsort(-np.log(nums[order])-rng.gumbel(size=len(order)))]
    bin0=np.digitize(nums,[2,5,10,25,50,100,300])
    quota=np.bincount(bin0[ac[bad]],minlength=8)
    for aligned in [True,False]:
        for j in order:
            if used[j] or (aligned and quota[bin0[j]]<nums[j]):continue
            i=ln[j];n=nums[j]-p[j]
            if need[i,0]>=n and need[i,1]>=p[j]:
                used[j]=True;need[i,0]-=n;need[i,1]-=p[j];quota[bin0[j]]-=nums[j]
    return used[ac]
def feats(x):
    length=(x>0).sum(1)
    pos=np.eye(21,dtype=np.float64)[x][:,:,1:]
    return csr_matrix(np.column_stack((np.eye(21)[length],pos.sum(1)/length[:,None],pos.reshape(len(x),-1))))
