"""Summarize a dev11 replay, or check both published CSVs without training."""
import argparse
import csv
import io
import sys
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parents[2]/'results'
VARIANTS = ('v19', 'v20', 'mean30', 'mean35')
PEOPLE = ('small', 'near', 'seated', 'edge', 'occluded', 'overlap', 'head_hidden', 'head_visible')
PAIRS = ('adjacent', 'wrists')
FIELDS = ('F1', 'precision', 'recall', 'TP', 'FP', 'bgFP', *PEOPLE, *PAIRS)
HEADER = ['variant', 'split', *FIELDS]
ASSIGNMENTS = {'original': slice(1), 'initial': slice(11),
               'additional': slice(11, 21), 'all': slice(21)}
WATCH = ('TP', 'small', 'occluded', 'adjacent', 'wrists')


def metrics(tp, fp):
    # All assignments cover the same 1,819 people in 617 dev11 photos.
    return [round(200*tp/(1819+tp+fp), 6), round(100*tp/(tp+fp), 6), round(100*tp/1819, 6)]


def read_rows(source):
    reader = csv.reader(source)
    if next(reader, None) != HEADER:
        raise ValueError('Unexpected dev11 CSV header')
    results = {k: [] for k in VARIANTS}
    for split in range(21):
        for tag in VARIANTS:
            row = next(reader, [])
            if len(row) != len(HEADER) or row[:2] != [tag, str(split)]:
                raise ValueError(f'Expected {tag} in split {split}, line {reader.line_num}')
            tp, fp, bg, *counts = map(int, row[5:])
            if (not 0 < tp <= 1819 or not 0 <= bg <= fp or min(counts) < 0
                    or max(counts[:len(PEOPLE)]) > tp):
                raise ValueError(f'Invalid counts for {tag} in split {split}')
            rates = metrics(tp, fp)
            if list(map(float, row[2:5])) != rates:
                raise ValueError(f'Inconsistent metrics for {tag} in split {split}')
            results[tag].append(dict(zip(FIELDS, [*rates, tp, fp, bg, *counts], strict=True)))
    if next(reader, None) is not None:
        raise ValueError('Unexpected extra dev11 rows')
    return results


def summarize(source):
    rows = read_rows(source)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(['assignments', 'variant', 'n', *FIELDS, 'F1_delta_vs_v20', 'F1_wins_vs_v20',
                     *['max_loss_vs_v19_'+key for key in WATCH]])
    for label, use in ASSIGNMENTS.items():
        for tag, runs in rows.items():
            subset = runs[use]
            means = [round(fmean(r[k] for r in subset), 6) for k in FIELDS]
            delta = [r['F1']-p['F1'] for r, p in zip(subset, rows['v20'][use], strict=True)]
            losses = [max(b[k]-r[k] for b, r in zip(rows['v19'][use], subset, strict=True)) for k in WATCH]
            writer.writerow([label, tag, len(subset), *means, round(fmean(delta), 6),
                             sum(d > 0 for d in delta), *losses])
    return output.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true', help='check the saved summary against all 84 rows')
    cli.add_argument('--results', type=Path, default=RESULTS, help='directory used by --check')
    args = cli.parse_args()
    try:
        if args.check:
            with (args.results/'guard21-repeated.csv').open(newline='') as source:
                summary = summarize(source)
            if summary != (args.results/'guard21-summary.csv').read_text():
                cli.error('guard21-summary.csv differs from the repeated results')
            print('Verified 84 dev11 rows and 16 summary rows.')
        else:
            sys.stdout.write(summarize(sys.stdin))
    except (OSError, ValueError, csv.Error) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
