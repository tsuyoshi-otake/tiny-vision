"""Check v16 scoring on dev11 with only the v15 rankers refitted in each fold."""
import csv
import math
import sys

from diagnose import ROOT, TAGS, branch, label_groups, match_image, overlap, percent, readsplit

GROUPS = ('small', 'near', 'seated', 'edge', 'occluded', 'adjacent', 'wrists')


def boxes(row, a, b, cfg, additional=()):
    base = [[p[k] for k in ('x', 'y', 'w', 'h', 'score')] for p in a['boxes']]
    assert a['boxes'] == b['boxes']
    threshold = cfg[2]/100

    def clip(v):
        return min(1, max(0, v))

    extra = []
    group = clip(math.log1p(len(base))-cfg[24]/100)
    for stream, offset in ((a, cfg[4]), (b, cfg[16])):
        for p, (_, oof) in zip(stream['peaks'], stream['scores'], strict=True):
            if p[7] >= threshold:
                continue
            near = clip((p[3]/row['height']-cfg[19]/100)*cfg[20])
            far = clip((cfg[22]-p[3])/cfg[23])
            head = min(cfg[7], max(0, p[8]-cfg[6]/100))
            z = oof + offset/100 + cfg[21]/100*far*group
            z += (cfg[5]/100+cfg[18]/100*near)*head
            if z >= 0:
                extra.append([*p[:4], .7+z])
    extra.extend(additional)
    keep = []
    for p in sorted(extra, key=lambda b: -b[4]):
        if all(overlap(p, q) < threshold for q in keep):
            keep.append(p)
    return sorted(base+keep, key=lambda b: -b[4])


def main():
    old = (ROOT/'release/vision-5k-v15.bin').read_bytes()
    new = (ROOT/'release/vision-5k-v16.bin').read_bytes()
    assert old[:4230] == new[:4230] and new[-25:-7] == old[-18:]
    cfg = list(new[-25:])
    refs = readsplit('dev')
    streams = [branch(tag, old[i:i+165], refs, cfg[2]/100)
               for tag, i in zip(TAGS, (4230, 4395), strict=True)]
    groups = list(map(label_groups, refs))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['split', 'rank', 'head_gain', 'group_gain', 'TP', 'FP', 'FN', 'control_FP',
                     'F1_pct', *GROUPS])
    for head, group in [(0, 0), (cfg[18], 0), (0, cfg[21]), (cfg[18], cfg[21])]:
        params = cfg.copy()
        params[18], params[21] = head, group
        tp = fp = fn = bg = 0
        totals = dict.fromkeys(GROUPS, 0)
        for r, a, b, labels in zip(refs, *streams, groups, strict=True):
            pred = boxes(r, a, b, params)
            hit, ignore = match_image(r, pred)
            tp += len(hit)
            fn += len(r['gt'])-len(hit)
            fp += len(pred)-len(hit)-ignore
            if not r['gt']:
                bg += len(pred)-ignore
            for name in GROUPS:
                items = labels[name]
                if name in ('adjacent', 'wrists'):
                    totals[name] += sum(u in hit and v in hit for u, v in items)
                else:
                    totals[name] += len(hit.intersection(items))
        writer.writerow(['dev11', 'rank_oof5', head/100, group/100, tp, fp, fn, bg,
                         percent(2*tp, 2*tp+fp+fn), *totals.values()])


if __name__ == '__main__':
    main()
