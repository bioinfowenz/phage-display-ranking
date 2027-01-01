"""Paths and shared definitions. Original Result 3 scripts and data are read-only."""
import sys,os,importlib,tarfile
from pathlib import Path
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'

CODE=Path(__file__).resolve().parent

from common import *
mod=importlib.import_module
E=R3/'temporal'
I=E/'inputs'
P=E/'scores'
for folder in (E,I,P): folder.mkdir(parents=True,exist_ok=True)
PAT=r'[YF]YC([ACDEFGHIKLMNPQRSTVWY]{3,20})WG.G'
def tables():
    with tarfile.open(PUB/'D6_AVIDa_hIL6/libtable.tar.gz') as tf:
        d=pd.read_csv(tf.extractfile('libtable/libtable_IL-6_WTs.tsv'),sep='\t')
    return d
def matrix(t):
    with np.load(I/(t+'.npz'),allow_pickle=False) as z:return dict(z)
def tasks():
    return pd.read_csv(E/'03_eligibility.csv').query("status=='fit'").task.tolist()
def emit(name,values):write(E,name+'.csv',values)
def tab(name):return pd.read_csv(next(E.glob(name+'_*.csv')))
