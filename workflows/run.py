"""Run optional reconstructions in separate processes with fixed input checks."""
from pathlib import Path
import argparse
import csv
import hashlib
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGES = {
    'reads': ('read_counts', 'liu_counts', 'check_masks'),
    'vhh': ('vhh_prepare', 'vhh_fit'),
    'counter': tuple(p.stem for p in sorted(HERE.glob('counter_*.py'))),
}

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['all','verify',*STAGES])
    cli.add_argument('source',type=Path)
    cli.add_argument('--out',type=Path,default=Path('work/extended'))
    cli.add_argument('--workers',type=int,default=4,choices=range(1,17))
    args=cli.parse_args()
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        cli.error('Please enable assertion checks.')
    src=args.source.resolve()
    out=args.out.resolve()
    if src==out or src in out.parents:
        cli.error('Use a separate output directory.')
    env=dict(os.environ,PHAGE_PUBLIC=str(src),PHAGE_WORK=str(out),
             EV_WORKERS=str(args.workers), R5_WORKERS=str(args.workers),
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',
             MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    with (HERE/'files.csv').open() as stream:
        for record in csv.DictReader(stream):
            path=src/record['file']
            with path.open('rb') as file:
                if hashlib.file_digest(file,'sha256').hexdigest()!=record['sha256']:
                    raise ValueError(f'Unexpected checksum for {path.name}')
            print('Verified',record['file'],flush=True)
    for stage, scripts in STAGES.items():
        if args.stage not in ('all',stage):
            continue
        for name in scripts:
            print('Running',name,flush=True)
            subprocess.run([sys.executable,str(HERE/(name+'.py'))],check=True,env=env)
        if stage=='vhh':
            import pandas as pd
            root=out/'vhh'/'temporal'/'scores'
            for label, n in [('Temporal',9914),('Range18',7931),('Range18Support5',2686),('Range18Pre1',5205)]:
                tab=pd.read_parquet(root/(label+'.parquet'))
                assert len(tab)==n and tab.key.is_unique
                assert tab[[arm+str(i) for arm in ['Full','Matched','Purge'] for i in range(5)]].notna().all().all()
                print('Checked', label, n, flush=True)

if __name__=='__main__':
    main()
