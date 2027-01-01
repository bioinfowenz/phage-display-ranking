"""Shared study conventions. Features and labels are kept separate from the split logic."""
from pathlib import Path
import os,sys

from study import *
R3=ROOT/'vhh'
MAT=R3/'inputs'; RAW=R3/'scores'; FIT=R3/'logs'
for path in (R3,MAT,RAW,FIT):path.mkdir(parents=True,exist_ok=True)
PRIMARY=['BSA','Ranibizumab']
TASK=PRIMARY+['TGFb','TGFb_holdout','TGFb_reverse']
SEEDS=[261221,261222,261223,261224,261225]
CONDITIONS=['Full','Matched','Direct','Purge']
EPOCHS=8
def read(task):
    with np.load(MAT/(task+'.npz'),allow_pickle=False)as f:return {k:f[k]for k in f.files}
def encode(seq):
    code={c:i+1 for i,c in enumerate(sorted(AA))}
    x=np.zeros((len(seq),20),np.uint8)
    for i,s in enumerate(seq):
        j=(20-len(s))//2;x[i,j:j+len(s)]=[code[t]for t in s]
    return x
def train(d,fold,mode,k):
    if mode=='Full':return np.ones(len(d['a']),bool)
    if mode=='Purge':return d['purge']!=fold
    if mode=='Direct':return d['direct']!=fold
    if mode=='Matched':return ~d['deletions'][fold,k]
    if mode=='ReadMatch':return ~d['rmatch'][fold,k]
    if mode=='RowMatch':return ~d['gmatch'][fold,k]
    raise ValueError(mode)
def infer_folds(task):return range(5) if task in PRIMARY+['TGFb_holdout'] else [0]
def predfile(t,y,k,f,c):return RAW/f'{t}_{y}_{k}_{f}_{c}.npy'
