"""Build the two main replicate-screen comparisons using published data tables."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ('BSA', 'Ranibizumab')
SEEDS = range(261221, 261226)
POOLS = ('original', 'S5', 'Pre1')
LETTERS = 'ACDEFGHIKLMNPQRSTVWY'
LIU = 'R2R3_enrichment_replicates_I_II.csv'
PSR = '00Library_Biophysics_486Abs(1).csv'


def supplement():
    return ZipFile(ROOT / 'Supplementary_Data_1.zip')


def rows(archive, filename):
    with archive.open('Supplementary_Data_1/' + filename) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')))


def key(s):
    return hashlib.sha256(s.encode('ascii')).hexdigest()[:20]


def read_inputs(folder):
    with supplement() as archive:
        hashes = {v['filename']: v['sha256'] for v in rows(archive, 'source_files.csv')}
    for name in ['data.zip', LIU, PSR]:
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError('Source checksum mismatch for ' + name)
    with ZipFile(folder/'data.zip') as z:
        bsa = []
        for batch in ('a', 'b'):
            stem = 'data/classification/bsa_' + batch + '/data.'
            seqs = z.read(stem + 'tsv').decode().splitlines()
            labels = z.read(stem + 'target').decode().splitlines()
            if len(set(seqs)) != len(seqs) or set(labels) != {'1\t0', '0\t1'}:
                raise ValueError('Unexpected BSA data')
            bsa.append(dict(zip(seqs, (int(v[0]) for v in labels), strict=True)))
        hold = {r['CDR-H3'].strip() for r in csv.DictReader(
            io.StringIO(z.read('data/TableS1.csv').decode('utf-8-sig')))}
    with (folder/PSR).open(encoding='utf-8-sig', newline='') as stream:
        other = {r[4].strip() for r in list(csv.reader(stream))[2:]}
    if len(hold) != 48 or len(other) != 485 or not all(s.startswith('CAR') for s in other):
        raise ValueError('Unexpected assay exclusion cohorts')
    hold.update(other)
    hold.update(s[3:] for s in other)
    with (folder/LIU).open(encoding='utf-8-sig', newline='') as stream:
        header, *records = csv.reader(stream)
    if len(records) != len({r[0] for r in records}):
        raise ValueError('Nonunique source rows')
    ran = []
    for batch in (1, 2):
        col = header.index(f'log(R3/R2) replicate {batch}')
        ran.append({r[0]: float(r[col]) for r in records if r[col]})
    return {'BSA': bsa, 'Ranibizumab': ran}, hold


def components(strings):
    """Join equal-length strings differing at one position. Use lexical minima as roots."""
    seq = sorted(set(strings))
    parent = dict(zip(seq, seq))

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for j in range(max(map(len, seq))):
        seen = {}
        for s in seq:
            if len(s) <= j:
                continue
            token = s[:j] + s[j+1:]
            if token in seen:
                left, right = find(s), find(seen[token])
                parent[max(left, right)] = min(left, right)
            else:
                seen[token] = s
    return {s: find(s) for s in seq}


def exclude(pair, hold):
    ref, test = [{s: v for s, v in d.items() if set(s) <= set(LETTERS)
                  and np.isfinite(v)} for d in pair]
    graph = components(set(ref) | set(test) | hold)
    blocked = {graph[s] for s in hold}
    # Preserve original non-overlap even if a reference sequence later fails QC.
    return [{s: int(d[s] > 0) for s in sorted(d) if graph[s] not in blocked
             and (i == 0 or s not in ref)} for i, d in enumerate((ref, test))]


def graph_regions(a, u, original):
    seq = a + u
    roots = components(seq)
    # Original clustering used sorted component hashes for reproducible tie breaking.
    ids = [key(roots[s]) if original else roots[s] for s in seq]
    _, groups = np.unique(ids, return_inverse=True)
    ac, uc = groups[:len(a)], groups[len(a):]
    zone = np.where(np.isin(uc, ac), 'I', 'D')
    for j in range(max(map(len, a))):
        lookup = {s[:j]+s[j+1:] for s in a if len(s) > j}
        for i, s in enumerate(u):
            if len(s) > j and s[:j]+s[j+1:] in lookup:
                zone[i] = 'N'
    return ac, uc, zone


def split_folds(ac, uc, zone, ay, uy):
    """Greedy allocation of intact components to five fixed test folds."""
    ids, inv = np.unique(uc, return_inverse=True)
    z = np.zeros((len(ids), 8))
    for j, region in enumerate('NID'):
        for y in (0, 1):
            z[:, 2*j+y] = np.bincount(inv, weights=(zone == region) & (uy == y))
    for y in (0, 1):
        z[:, 6+y] = np.bincount(ac[ay == y], minlength=ids.max()+1)[ids]
    z /= np.maximum(z.sum(0)/5, 3)
    z[:, 2:4] *= .38
    z[:, 6:] *= .72
    total = np.zeros((5, 8))
    assigned = np.zeros(len(z), dtype=int)
    for i in np.argsort(-(z*z).sum(1), kind='stable'):
        chosen = np.argmin(total @ z[i])
        assigned[i] = chosen
        total[chosen] += z[i]
    return assigned[inv]


def matched(ac, ay, length, bad, seed):
    """Delete unrelated whole components. Match label x length exactly, size if feasible."""
    size = np.bincount(ac)
    positive = np.bincount(ac, weights=ay).astype(int)
    take = np.zeros(len(size), dtype=bool)
    blocked = np.bincount(ac, weights=bad) > 0
    widths = np.zeros(len(size), dtype=int)
    widths[ac] = length
    strata = length*2 + ay
    need = np.bincount(strata[bad], minlength=42).reshape(21, 2)
    order = np.flatnonzero(~blocked & (size > 0) & (need.sum(1)[widths] > 0))
    rng = np.random.default_rng(seed)
    order = order[np.argsort(-np.log(size[order])-rng.gumbel(size=len(order)))]
    bins = np.digitize(size, [2, 5, 10, 25, 50, 100, 300])
    quota = np.bincount(bins[ac[bad]], minlength=8)
    for by_size in (True, False):
        for i in order:
            if take[i] or (by_size and quota[bins[i]] < size[i]):
                continue
            k = widths[i]
            neg = size[i] - positive[i]
            if need[k, 0] >= neg and need[k, 1] >= positive[i]:
                take[i] = True
                need[k] -= (neg, positive[i])
                quota[bins[i]] -= size[i]
    selected = take[ac]
    if need.any() or np.any(selected & bad) or selected.sum() != bad.sum():
        raise ValueError('Unmatched label and length budgets')
    return selected


def encode(strings):
    data = np.zeros((len(strings), 20), dtype=np.uint8)
    codes = {s: i+1 for i, s in enumerate(LETTERS)}
    for i, s in enumerate(strings):
        offset = (20-len(s))//2
        data[i, offset:offset+len(s)] = [codes[c] for c in s]
    return data


def prepare(task, pool, sides, masks, fixed_fold, out):
    original = pool == 'original'
    keep = [np.ones(len(d), dtype=bool) if original else masks[f'{task}_{pool}_{side}']
            for d, side in zip(sides, ('reference', 'test'))]
    a, u = [[s for s, ok in zip(d, sel, strict=True) if ok] for d, sel in zip(sides, keep)]
    if set(a) & set(u):
        raise ValueError('Overlapping sequences')
    ay, uy = [np.array([d[s] for s in items]) for items, d in zip((a, u), sides)]
    ac, uc, zone = graph_regions(a, u, original)
    fold = split_folds(ac, uc, zone, ay, uy) if original else fixed_fold[keep[1]]
    owner = np.full(max(ac.max(), uc.max())+1, -1)
    owner[uc] = fold
    if not np.array_equal(owner[uc], fold):
        raise ValueError('Component crosses folds')
    purge = owner[ac]
    length = np.array(list(map(len, a)))
    deletions = np.array([[matched(ac, ay, length, purge == f, seed+100*f)
                          for seed in SEEDS] for f in range(5)])
    dst = out/f'{task}_{pool}'
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst/'design.npz', a=encode(a), u=encode(u), ay=ay, uy=uy, ac=ac, uc=uc,
                        zone=zone, fold=fold, purge=purge, deletions=deletions,
                        reference_index=np.flatnonzero(keep[0]), test_index=np.flatnonzero(keep[1]))
    # Ordinals are zero-based in the eligible, sorted, original reference and test lists.
    for side, values, labels, grp, f, flags, regions in [
        ('reference', a, ay, ac, purge, keep[0], None),
        ('test', u, uy, uc, fold, keep[1], zone)]:
        with (dst/(side+'.csv')).open('w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['original_index','sequence_key','label','component','linked_test_fold','region'])
            for j, idx in enumerate(np.flatnonzero(flags)):
                w.writerow([idx, key(values[j]), labels[j], grp[j], f[j],
                            regions[j] if regions is not None else ''])
    with (dst/'deletions.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['fold','seed','arm','component','n_reference','n_positive'])
        count = np.bincount(ac)
        hits = np.bincount(ac, weights=ay).astype(int)
        for f in range(5):
            for k, seed in enumerate(SEEDS):
                for arm, mask in [('Purge',purge == f),('Matched',deletions[f,k])]:
                    for c in np.unique(ac[mask]):
                        w.writerow([f, seed, arm, c, count[c], hits[c]])
    print(task, pool, 'reference, test, positive, mean removed', len(a), len(u), uy.sum(),
          (purge >= 0).sum()/5, flush=True)
    return fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing three published data files')
    parser.add_argument('--out', type=Path, default=Path('work'))
    args = parser.parse_args()
    files, hold = read_inputs(args.source)
    with np.load(ROOT/'eligibility.npz', allow_pickle=False) as masks:
        for task in TASKS:
            sides = exclude(files[task], hold)
            base = prepare(task, 'original', sides, masks, None, args.out)
            for pool in POOLS[1:]:
                prepare(task, pool, sides, masks, base, args.out)


if __name__ == '__main__':
    main()
