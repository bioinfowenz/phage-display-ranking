"""Compute AUROC gains (Fig. 2, main comparisons) and uncapped lists (Figs. 4I, 5B, S5J).

Rows in design.npz determine the order of every score file. Use the outputs
of fit.py or compatible saved predictions. No across-fold pairs are formed.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from prepare import TASKS, SEEDS, POOLS, supplement, rows


def write(path, data):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def read_score(path, n):
    a = np.load(path, allow_pickle=False).astype(float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError('Invalid score file ' + str(path))
    return a


def fold_concordance(score, positives, negatives, weights):
    """Weighted positive > negative counts. Equal scores get half credit."""
    neg = negatives[np.argsort(score[negatives], kind='stable')]
    lo = np.searchsorted(score[neg], score[positives], side='left')
    hi = np.searchsorted(score[neg], score[positives], side='right')
    result = np.empty(len(weights))
    for i in range(0, len(weights), 128):
        block = weights[i:i+128]
        sums = np.zeros((len(block), len(neg)+1))
        np.cumsum(block[:, neg], axis=1, out=sums[:, 1:])
        result[i:i+len(block)] = np.einsum('ij,ij->i', block[:, positives],
                                         (sums[:, lo]+sums[:, hi])*.5)
    return result


def gain_by_region(folder, design, input_mask, mode, draws):
    # First row is observed. All three modes share the original component draws.
    # Keep folds separate until the two conditional gains in Fig. 2E are weighted.
    numerator = np.zeros((draws+1, 5, 3, 3))
    mass = np.zeros_like(numerator)
    for f in range(5):
        test = design['fold'] == f
        y, region = design['uy'][test], design['zone'][test]
        inv = np.unique(design['uc'][test], return_inverse=True)[1]
        size = np.bincount(inv)
        rng = np.random.default_rng(261221 + 101*f)
        weights = np.ones((draws+1, len(size)))
        for j in range(1, draws+1):
            weights[j] = np.bincount(rng.integers(0, len(size), len(size)), minlength=len(size))
        if mode == 'cluster':
            weights /= size
        keep = input_mask[test] if mode == 'Pre1' else np.ones(len(y), dtype=bool)
        weights = weights[:, inv[keep]]
        cells = [[np.flatnonzero((y[keep] == label) & (region[keep] == z))
                  for z in 'NID'] for label in (1, 0)]
        predictions = [(sign, read_score(folder/f'{arm}_{f}_{k}.npy', len(y))[keep])
                       for sign, arm in [(1, 'Matched'), (-1, 'Purge')] for k in range(len(SEEDS))]
        for r, pos in enumerate(cells[0]):
            for c, neg in enumerate(cells[1]):
                mass[:, f, r, c] = weights[:, pos].sum(1)*weights[:, neg].sum(1)
                for sign, pred in predictions:
                    numerator[:, f, r, c] += sign*fold_concordance(pred, pos, neg, weights)/len(SEEDS)
    return numerator, mass


def summarize(x):
    ok = x[1:][np.isfinite(x[1:])]
    lim = np.quantile(ok, [.025, .975]) if len(ok) >= 1900 else ('', '')
    return dict(point=x[0], low=lim[0], high=lim[1], valid=len(ok))


def common_fold_gains(delta, mass):
    """Figure 2E. Normalize each group within folds, then apply common pair weights."""
    total = mass.sum(axis=(2, 3))
    nd = mass[:, :, 0, 2]
    rest = total - nd
    nd_delta = delta[:, :, 0, 2]
    rest_delta = delta.sum(axis=(2, 3)) - nd_delta
    # A draw needs both groups in every contributing fold. A fold with
    # no pairs carries zero weight. Row zero is the observed sample.
    valid = (total.sum(axis=1) > 0) & ((total == 0) | ((nd > 0) & (rest > 0))).all(axis=1)

    def weighted_pp(changes, count):
        rates = np.divide(changes, count, out=np.zeros_like(changes), where=count > 0)
        result = np.full(len(total), np.nan)
        result[valid] = 100 * (rates[valid]*total[valid]).sum(axis=1)/total[valid].sum(axis=1)
        return result

    a = weighted_pp(nd_delta, nd)
    b = weighted_pp(rest_delta, rest)
    return {'ND_common_pp': a, 'other_common_pp': b, 'gap_common_pp': a-b}


def gains(task, root, draws):
    folder = root/f'{task}_original'
    with np.load(folder/'design.npz', allow_pickle=False) as z:
        design = {v:z[v] for v in ('uy','fold','zone','uc')}
    with np.load(root/f'{task}_Pre1/design.npz', allow_pickle=False) as z:
        mask = np.zeros(len(design['uy']), dtype=bool)
        mask[z['test_index']] = True
    for mode in ('sequence', 'cluster', 'Pre1'):
        fold_delta, fold_n = gain_by_region(folder, design, mask, mode, draws)
        delta, n = fold_delta.sum(axis=1), fold_n.sum(axis=1)
        total = n.sum((1, 2))
        overall = delta.sum((1, 2))/total
        dd = delta[:, 2, 2]/n[:, 2, 2]
        ff = delta[:, 1:, 1:].sum((1, 2))/n[:, 1:, 1:].sum((1, 2))
        nd = delta[:, 0, 2]/total
        metrics = {'overall':overall, 'DD':dd, 'overall_minus_DD':overall-dd,
                   'FF':ff, 'FF_minus_DD':ff-dd, 'ND_minus_others':2*nd-overall}
        for r, a in enumerate('NID'):
            for c, b in enumerate('NID'):
                metrics[a+b+'_share'] = n[:,r,c]/total
                metrics[a+b+'_contribution'] = delta[:,r,c]/total
        # ND_minus_others compares contributions to total gain in AUROC units.
        # The common-weight conditional contrast is in percentage points.
        if mode == 'sequence':
            metrics.update(common_fold_gains(fold_delta, fold_n))
        for metric, values in metrics.items():
            yield dict(task=task, mode=mode, metric=metric, **summarize(values))
        print(task, mode, 'overall, DD, paired contrast', overall[0], dd[0], summarize(overall-dd),
              flush=True)


def full_scores(folder, n):
    return np.stack([read_score(folder/f'Full_-1_{k}.npy', n) for k in range(len(SEEDS))])


def shortlists(task, root):
    original = root/f'{task}_original'
    with np.load(original/'design.npz', allow_pickle=False) as z:
        y0, zone0 = z['uy'], z['zone']
    scores = full_scores(original, len(y0))
    for pool in POOLS[1:]:
        folder = root/f'{task}_{pool}'
        with np.load(folder/'design.npz', allow_pickle=False) as z:
            idx, y = z['test_index'], z['uy']
            d = (zone0[idx]=='D') & (z['zone']=='D')
        np.testing.assert_array_equal(y0[idx], y)
        with (folder/'test.csv').open(encoding='utf-8', newline='') as stream:
            keys = np.array([r['sequence_key'] for r in csv.DictReader(stream)])
        before, after = scores[:,idx], full_scores(folder, len(y))
        for omit in range(6):
            keep = np.arange(1, 6) != omit
            a, b = [np.lexsort((keys, -pred[keep].mean(0))) for pred in (before, after)]
            da, db = a[d[a]], b[d[b]]
            for k in (6, 12, 24, 48):
                m, n = d[a[:k]].sum(), d[b[:k]].sum()
                # Fig. 4I uses the unrestricted lists. Fig. 5B also reranks within stable D.
                both = np.intersect1d(a[:k], b[:k], assume_unique=True)
                shared_hits = y[both].sum()
                yield dict(task=task, pool=pool, K=k, omitted=omit, total=len(y), positives=y.sum(),
                           stable_D=d.sum(), stable_D_pos=y[d].sum(), hits0=y[a[:k]].sum(),
                           hits1=y[b[:k]].sum(), slots0=m, slots1=n, D_in_pool0=y[da[:m]].sum(),
                           D_in_pool1=y[db[:n]].sum(), D_only0=y[da[:k]].sum(), D_only1=y[db[:k]].sum(),
                           shared_D=len(set(da[:k]) & set(db[:k])), old_at_new=y[da[:n]].sum(),
                           new_at_old=y[db[:m]].sum(), shared_at_new=len(set(da[:n]) & set(db[:n])),
                           shared_at_old=len(set(da[:m]) & set(db[:m])),
                           shared=len(both), shared_hits=shared_hits,
                           lost_hits=y[a[:k]].sum()-shared_hits,
                           added_hits=y[b[:k]].sum()-shared_hits)


def verify(table, lists, draws):
    """Compare only after computing all outputs. Point differences can arise across CPUs."""
    def close(x, y):
        np.testing.assert_allclose(float(x), float(y), rtol=0, atol=1e-7)
    def by_key(obj):
        return obj['task'], obj['mode'], obj['metric']
    lookup = {by_key(r):r for r in table}
    with supplement() as z:
        validation = rows(z, 'tables/Fig2/both_CD_F_contrasts.csv')
        for r in validation:
            if r['contrast'] != 'All_minus_DD_gain':
                continue
            actual = lookup[r['task'],r['weighting'],'overall_minus_DD']
            for fld in (['point','low','high','valid'] if draws == 2000 else ['point']):
                close(actual[fld],r[fld])
        for r in rows(z, 'tables/01_pair_composition.csv'):
            nd = lookup[r['task'],'sequence','ND_contribution']['point']
            gain = lookup[r['task'],'sequence','overall']['point']
            close(nd/gain,r['ND_fraction'])
        for r in rows(z, 'tables/Fig2/2I_gains.csv'):
            actual = lookup[by_key(r)]
            for fld in (['point','low','high','valid'] if draws == 2000 else ['point']):
                close(actual[fld], r[fld])
        # Both conditional gains and their paired difference use common fold weights.
        panel = {(r['screen'],r['stat']): r for r in rows(z, 'tables/Fig2/main_E_statistics.csv')}
        for task in TASKS:
            for name in ('ND_common_pp', 'other_common_pp', 'gap_common_pp', 'ND_minus_others'):
                actual = lookup[task,'sequence',name]
                stat = 'ND_minus_rest_contribution' if name == 'ND_minus_others' else name
                target = panel[task,stat]
                for field in (['point','low','high','valid'] if draws == 2000 else ['point']):
                    close(actual[field], target[field])
        tiles = {(r['task'],r['filter'],int(r['K']),r['group']): r
                 for r in rows(z, 'tables/Fig4_5/lists/03_by_membership.csv')}
        source = rows(z, 'tables/Fig4_5/lists/02_leave_one_out.csv')
        for r, ref_row in zip(lists, rows(z, 'tables/Fig4_5/5B_budgets.csv'), strict=True):
            if any(str(r[k]) != v for k, v in ref_row.items()):
                raise ValueError('Shortlist differs at ' + str((r['task'], r['pool'], r['K'], r['omitted'])))
        ref = {(r['task'],r['filter'],int(r['K']),int(r['omitted'])):r for r in source}
        for r in lists:
            expected = ref[r['task'],r['pool'],r['K'],r['omitted']]
            for name in ('hits0','hits1','slots0','slots1','D_in_pool0','D_in_pool1',
                         'D_only0','D_only1','shared_D','shared'):
                close(r[name],expected[name])
            if r['omitted'] == 0:
                for group in ('shared','lost','added'):
                    tile = tiles[r['task'],r['pool'],r['K'],group]
                    count = r['shared'] if group == 'shared' else r['K'] - r['shared']
                    close(count, tile['n'])
                    close(r[group + '_hits'], tile['hits'])
    print('Matched Fig. 2E, paired contrasts, N-D fractions, Fig. 4I membership groups and',
          len(lists), 'shortlist rows.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('work'))
    parser.add_argument('--points-only', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    draws = 0 if args.points_only else 2000
    records = [r for task in TASKS for r in gains(task, args.out, draws)]
    lists = [r for task in TASKS for r in shortlists(task, args.out)]
    write(args.out/'gains.csv', records)
    write(args.out/'shortlists.csv', lists)
    if args.verify:
        verify(records, lists, draws)
