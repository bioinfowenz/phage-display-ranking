"""Recalculate screen contrasts from aggregate data and check the reported counts.

Run in the repository or in the unpacked Supplementary_Data_1 directory.
--source is optional and requires prepare.py from the repository.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np


BASE = Path(__file__).resolve().parent


def read(name):
    archive = BASE / 'Supplementary_Data_1.zip'
    if archive.exists():
        with ZipFile(archive) as z:
            return z.read('Supplementary_Data_1/' + name)
    return (BASE / name).read_bytes()


def records(name):
    return list(csv.DictReader(io.StringIO(read(name).decode('utf-8-sig'))))


def table(name):
    return records('tables/' + name + '.csv')


def agree(actual, expected, tolerance=0):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def fields(row, names):
    return [float(row[k]) for k in names.split()]


def source_check(folder):
    """Rebuild the exclusion graph using the two public files, without scoring."""
    from prepare import PSR, components

    hashes = {r['filename']: r['sha256'] for r in records('source_files.csv')}
    for name in ('data.zip', PSR):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError('Source checksum mismatch for ' + name)

    with ZipFile(folder / 'data.zip') as z:
        batches = {}
        for name in ('bsa_a', 'bsa_b', 'tgfb_a', 'tgfb_b', 'bv'):
            p = 'data/classification/' + name + '/data.'
            seq = z.read(p + 'tsv').decode().splitlines()
            lab = z.read(p + 'target').decode().splitlines()
            if len(set(seq)) != len(seq) or set(lab) != {'0\t1', '1\t0'}:
                raise ValueError('Unexpected input for ' + name)
            batches[name] = dict(zip(seq, (int(y[0]) for y in lab), strict=True))
        assays = {r['CDR-H3'].strip() for r in csv.DictReader(
            io.StringIO(z.read('data/TableS1.csv').decode('utf-8-sig')))}
    with (folder / PSR).open(encoding='utf-8-sig', newline='') as f:
        yeast = {r[4].strip() for r in list(csv.reader(f))[2:]}
    if len(assays) != 48 or len(yeast) != 485 or not all(x.startswith('CAR') for x in yeast):
        raise ValueError('Unexpected assay identifiers')
    assays.update(yeast)
    assays.update(s[3:] for s in yeast)
    first = batches['tgfb_a']
    for row in table('Fig1/TGFb_batch_overlap'):
        items = [s for s, y in batches['tgfb_b'].items() if y == int(row['batch_B_label'])]
        agree([len(items), *(sum(first.get(s) == v for s in items) for v in (1, 0, None))],
              fields(row, 'n positive_in_A negative_in_A absent_from_A'))

    baseline = {}
    sources = {'BSA': 'bsa_a', 'TGFb': 'tgfb_a', 'BV': 'bv'}
    ref = {(r['omit'], r['train_source']): r for r in table('Fig6/34_exclusion_graph')}
    for tag, omit in [('None', ()), ('TGFb B', ('tgfb_b',)), ('TGFb A+B', ('tgfb_b', 'tgfb_a'))]:
        items = set().union(*(b for k, b in batches.items() if k not in omit))
        root = components(items | assays)
        excluded = {root[s] for s in assays}
        for model, source in sources.items():
            if source in omit:
                continue
            labels = batches[source]
            keep = {s for s in labels if root[s] not in excluded}
            base = baseline.setdefault(model, keep)
            agree([len(keep), sum(labels[s] for s in keep), len(base - keep), len(keep - base)],
                  fields(ref[tag, model], 'n positive removed_vs_full added_vs_full'))
    print('Public classification tables and exclusion graphs verified.')


def batches_and_depth():
    label_rows = table('Fig1/TGFb_batch_overlap')
    detection = {(r['batch'], int(r['label'])): r for r in table('Fig1/detection_by_batch')
                 if r['task'] == 'TGFb' and r['rule'] == 'reads'}
    flow = {r['version']: r for r in table('Fig1/overlap')
            if r['task'] == 'TGFb' and r['direction'] == 'AB'}
    for r in label_rows:
        v = int(r['batch_B_label'])
        n, pos, neg, missing = fields(r, 'n positive_in_A negative_in_A absent_from_A')
        agree(pos + neg + missing, n)
        end = 'pos' if v else 'neg'
        agree([pos + neg, missing], fields(flow['published'], f'seen_{end} unseen_{end}'))
        row = detection['B', v]
        a, b, both, neither = fields(row, 'only_A only_B both neither')
        agree([a + b + both + neither, int(row['n'])], [n, n])
        if v:
            print(f'TGF-beta B positives: {pos+neg:.0f}/{n:.0f} listed in A, '
                  f'{b+both:.0f}/{n:.0f} detected in B reads.')
    final = flow['protected']
    agree(fields(final, 'unseen_pos unseen_neg'), [0, 4961])
    for r in table('Fig6/34_exclusion_graph'):
        original = next(t for t in table('Fig6/07_training') if t['task'] == r['train_source'])
        agree(fields(r, 'n positive removed_vs_full added_vs_full'),
              fields(original, 'train train_pos') + [0, 0])

    depth = table('Fig1/S1f_depth_draws')
    for r in table('Fig1/panel_S1f'):
        values = [float(t['rd']) for t in depth if t['reference'] == r['reference']]
        agree([len(values), int(r['n_trials']), int(r['depth'])], [50, 50, 273499])
        agree([np.mean(values), *np.quantile(values, [0.025, 0.975])],
              fields(r, 'mean_rd q025 q975'), 1e-9)
        print(f"{r['reference']} mean positivity gap: {100*np.mean(values):.1f} pp")


def pools_and_pairs():
    tests = {(r['residues'], r['filter']): r for r in table('Fig3/AVIDa_test_sets')}
    counts = {r['task']: r for r in table('Fig3/AVIDa_03_eligibility')}
    for span, tags in [('10-20', ['Temporal', 'Pre1', 'Support5']),
                       ('10-18', ['Range18', 'Range18Pre1', 'Range18Support5'])]:
        for f, tag in zip(['Main', 'Input', 'Total5'], tags):
            r = tests[span, f]
            agree(fields(r, 'late shared n positive'), fields(counts[tag], 'rawB common U Upos'))
        main = tests[span, 'Main']
        agree(int(main['late']) - int(main['shared']), int(main['n']))
        print('AVIDa', span, 'main/input/total5:', *(tests[span, f]['n']
                                                   for f in ('Main', 'Input', 'Total5')))

    ranks = table('Fig6/33_fc_concordance')
    good, total = 0, 0
    for r in ranks:
        a, b, n, gt, eq, lt = fields(r, 'Fc anti_id pairs higher equal lower')
        agree([a * b, gt + eq + lt], [n, n])
        good += gt + 0.5 * eq
        total += n
    ref = next(r for r in table('08_Fc_pairs') if r['score'] == 'risk')
    agree([total, good/total], fields(ref, 'within_pairs AUROC'), 1e-9)
    print(f'Within-target Fc concordance: {good:g}/{total:g} = {good/total:.4f}')

    for task in ('BSA', 'Ranibizumab'):
        runs = [r for r in table('Fig2/main_B_runs') if r['task'] == task]
        agree(sorted(int(r['seed']) for r in runs), np.arange(261221, 261226))
        gains = [float(r['left']) - float(r['right']) for r in runs]
        agree(gains, [float(r['delta']) for r in runs], 2e-9)
        print(f'{task} five-run gain range: {min(gains):.4f} to {max(gains):.4f}')


def psr():
    """Use separate point estimates and paired bootstrap differences for CIs."""
    ref = {r['task']: r for r in table('Fig6/31_screen_contrasts')}
    scores = {(r['task'], r['model']): r for r in table('Fig6/23_screens')}
    lists = {(r['task'], r['model'], int(r['K'])): r for r in table('Fig6/32_psr_lists')}
    ends = {(r['model'], r['end']): r for r in table('07_PSR_ends')}
    results = []
    with np.load(io.BytesIO(read('draws/PSR_screen_differences.npz')), allow_pickle=False) as d:
        labels = d['screens'].tolist()
        if set(labels) != set(ref) or len(labels) != 7 or len(lists) != 28:
            raise ValueError('Screen combinations differ between files')
        arrays = {k: d['delta_' + k] for k in ('auc', 'ap')}
        for i, task in enumerate(labels):
            out = {'screens': task}
            for metric, field in [('auc', 'PSR'), ('ap', 'AP')]:
                diff = float(scores[task, 'Comp'][field]) - float(scores[task, 'CNN'][field])
                draws = arrays[metric][i]
                if len(draws) != 2001 or not np.all(np.isfinite(draws)):
                    raise ValueError('Missing paired draws')
                lo, hi = np.quantile(draws[1:], [0.025, 0.975])
                agree(draws[0], diff, 2e-10)
                agree([diff, lo, hi], fields(ref[task], f'{metric} {metric}_lo {metric}_hi'), 2e-10)
                out.update({f'delta_{metric}': diff, metric+'_lo': lo, metric+'_hi': hi})
            for k in (12, 48):
                for model in ('Comp', 'CNN'):
                    item = lists[task, model, k]
                    agree(int(item['high']), int(scores[task, model]['top'+str(k)]))
                    for end in ('high', 'low'):
                        count = int(item[end])
                        if not 0 <= count <= k:
                            raise ValueError('Impossible failure count')
                        if task == 'All':
                            other = 'composition' if model == 'Comp' else 'CNN'
                            agree(count, int(ends[other, end]['fail_'+str(k)]))
                        out[f'{end}{k}_{model}'] = count
                agree(out[f'high{k}_Comp'] - out[f'high{k}_CNN'], int(ref[task]['d'+str(k)]))
            results.append(out)
            print(f"{task:8} ΔAUROC {out['delta_auc']:+.3f}  ΔAP {out['delta_ap']:+.3f}  "
                  f"High 12: {out['high12_Comp']} vs {out['high12_CNN']}")
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, help='Repository mode: data.zip and PSR CSV directory')
    cli.add_argument('--output', type=Path, help='Write the PSR comparisons as CSV')
    args = cli.parse_args()
    batches_and_depth()
    pools_and_pairs()
    results = psr()
    if args.source:
        source_check(args.source)
    if args.output:
        with args.output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


if __name__ == '__main__':
    main()
