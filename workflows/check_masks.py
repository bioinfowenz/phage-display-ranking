"""Regenerate and verify the eight read-eligibility vectors without writing any source rows."""
from study import *
sys.path.insert(0, str(CODE_ROOT.parent))
from prepare import exclude as primary_exclude
sets, _, fcs, full, trimmed = load()
rebuilt = {}
for task in ('BSA', 'Ranibizumab'):
    base = primary_exclude(sets[task], fcs | full | trimmed)
    for side, batch, runs, seq in zip(('reference','test'), 'AB', ((49,61),(47,48)), base):
        ids = [sid(s) for s in seq]
        design = np.array([not ('C' in s or 'N' in s) and
             ((10<=len(s)<=16 and s.endswith('DY')) or (len(s)==18 and s.endswith('DV'))) for s in seq])
        counts = []
        for round_no, run in enumerate(runs, 2):
            if task == 'BSA':
                data = pd.read_parquet(OUT/'counts'/f'BSA_{batch}{round_no}.parquet')
                data['key'] = data.aa.map(sid)
            else:
                data = pd.read_parquet(RES/'qc'/f'SRR77264{run}.parquet')
            assert data.key.is_unique
            counts.append(data.set_index('key').strict.reindex(ids,fill_value=0).to_numpy())
        rebuilt[f'{task}_S5_{side}'] = design & ((counts[0]+counts[1])>=5)
        rebuilt[f'{task}_Pre1_{side}'] = design & (counts[0]>=1)
with np.load(CODE_ROOT.parent/'eligibility.npz',allow_pickle=False) as locked:
    assert set(locked.files) == set(rebuilt)
    for key,array in rebuilt.items():
        print(key,len(array),array.sum(),flush=True)
        np.testing.assert_array_equal(array,locked[key])
np.savez_compressed(ROOT/'eligibility.npz',**rebuilt)
print('Verified all eight read filters.')
