"""Run from repo root with python3 -B hl/round2/summarize.py FRESH OUT.

Requires the predictions written by bench.sh detect. Pool measurements are
optional until bench.sh pool has finished. Writes OUT/results/summary.json
and OUT/results/per-image.csv. Timings in the CSV are integer nanoseconds.
The report uses micro scores, nearest-rank p95 and ratios of total durations.

Group counts overlap. "exclusive" counts GT instances found only by that
detector. "novel_vs_*" counts GT found by one detector and missed by the
named comparator, irrespective of the third detector. Pairwise overlap
includes instances found by all three. No inference or threshold fitting.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
HL = HERE.parent
ROOT = HL.parent
sys.path.insert(0, str(HL))
from dev import iou

MODELS = ("v262", "old", "newhl")
BINS = {"old": HL / "person", "newhl": HERE / "person"}
GROUPS = {"small": 1, "near": 2, "seated": 4, "upright": 8}
PAIRS = list(combinations(MODELS, 2))
LABELS = ROOT / "results/pose11-boxes.json"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(actual, expected, where):
    """Compare all reported JS metrics with our independently computed ones."""
    for k, v in expected.items():
        a = actual[k]
        ok = math.isclose(a, v, rel_tol=1e-12) if isinstance(v, float) else a == v
        assert ok, (where, k, a, v)


def match(label, record):
    """Greedy match in detector order. On exact ties, use the later GT."""
    gt = label["gt"]
    hits = set()
    fp = ignored = distant = 0
    for raw in record["boxes"]:
        box = tuple(raw[k] for k in ("x", "y", "w", "h"))
        scores = [iou(box, other) for other in gt]
        best, index = max(((v, j) for j, v in enumerate(scores) if j not in hits),
                          default=(0, -1))
        if best >= .5:
            hits.add(index)
        elif any(iou(box, other) >= .5 for other in label["ignore"]):
            ignored += 1
        else:
            fp += 1
            distant += max(scores, default=0) < .1
    expected = {"people": len(gt), "tp": len(hits), "fp": fp, "ignored": ignored}
    verify(record, expected, label["id"])
    assert isinstance(record["ns"], int) and record["ns"] > 0
    return hits, distant


def score(row, label, records):
    hits = {}
    groups = {g: {j for j, box in enumerate(label["gt"]) if box[4] & mask}
              for g, mask in GROUPS.items()}
    row["people"] = len(label["gt"])
    for g, ids in groups.items():
        row[g] = len(ids)
    for name, record in records.items():
        hits[name], row[name + "_distant_fp"] = match(label, record)
        for k in ("tp", "fp", "ignored", "ns"):
            row[name + "_" + k] = record[k]
        row[name + "_fn"] = row["people"] - len(hits[name])
        for g, ids in groups.items():
            row[name + "_" + g] = len(hits[name] & ids)
    for name in MODELS:
        only = hits[name].copy()
        for other in MODELS:
            if other != name:
                only -= hits[other]
                row[name + "_novel_vs_" + other] = len(hits[name] - hits[other])
        row[name + "_exclusive"] = len(only)
    for a, b in PAIRS:
        row["both_" + a + "_" + b] = len(hits[a] & hits[b])
    row["all_three"] = len(set.intersection(*hits.values()))
    row["any_detector"] = len(set.union(*hits.values()))
    row["missed_by_all"] = row["people"] - row["any_detector"]


def lane_hashes(folder, settings, n):
    signature = hashlib.sha256(json.dumps(settings, separators=(",", ":"),
                                         ensure_ascii=False).encode()).hexdigest()
    digests = {}
    for part in range(4):
        data = load(folder / f"part-{part}.json")
        assert (data["part"], data["signature"]) == (part, signature), folder
        assert [r["i"] for r in data["rows"]] == list(range(part, n, 4))
        digests.update((r["i"], r["sha"]) for r in data["rows"])
    return digests


def collect(out, split, batches, stamps):
    labels = [(k, g) for k, group in batches.items() for g in group]
    base = out / ("base" if split == "fixed" else "new")
    totals, hashes = {}, {}
    for m in BINS:
        folder = out / m / split
        totals[m] = load(folder / "totals.json")
        cfg = totals[m]["settings"]
        verify(cfg, {**stamps["compare"], **stamps[m], **stamps[split]}, folder)
        hashes[m] = lane_hashes(folder, cfg, len(labels))
    rows = []
    for i, (group, label) in enumerate(labels):
        file = f"{label['id']:012d}.json"
        baseline = load(base / file)
        row = dict(split=group, index=i, id=label["id"])
        assert baseline["id"] == label["id"] and baseline["h"] == label["height"]
        if "width" in label:
            assert baseline["w"] == label["width"]
        expected = {k: baseline[k] for k in ("jpeg", "rgba", "w", "h")}
        expected.update(id=label["id"], split=group, i=i, source=digest(base / file))
        records = {}
        for m in BINS:
            path = out / m / split / file
            assert digest(path) == hashes[m][i], path
            data = load(path)
            verify(data, expected, path)
            verify(data["v262"], {k: baseline[k] for k in ("boxes", "ns", "cpuUs")}, path)
            assert data["v262"] == records.setdefault("v262", data["v262"]), path
            records[m] = data["hl"]
        score(row, label, records)
        rows.append(row)
    return rows, totals


def times(ns):
    ns = sorted(ns)
    n = len(ns)
    return dict(totalMs=sum(ns)/1e6, meanMs=sum(ns)/1e6/n, medianMs=median(ns)/1e6,
                p95Ms=ns[math.ceil(.95*n)-1]/1e6)


def summarize(rows, paired):
    def total(k):
        return sum(r[k] for r in rows)
    people = total("people")
    result = dict(images=len(rows), people=people)
    for m in MODELS:
        model = {k: total(m + "_" + k) for k in
                 ("tp", "fp", "fn", "ignored", "distant_fp", "exclusive")}
        tp, fp = model["tp"], model["fp"]
        assert model["fn"] == people - tp
        model.update(precision=tp/(tp+fp or 1), recall=tp/(people or 1),
                     f1=2*tp/(people+tp+fp or 1))
        for other in MODELS:
            if m != other:
                k = "novel_vs_" + other
                model[k] = total(m + "_" + k)
        model.update(times(r[m + "_ns"] for r in rows))
        result[m] = model
        if m != "v262":
            model["speedup"] = result["v262"]["totalMs"] / model["totalMs"]
    result["overlap"] = {k: total(k) for k in
                         ["all_three", "any_detector", "missed_by_all"] +
                         ["both_" + a + "_" + b for a, b in PAIRS]}
    result["groups"] = {}
    for g in GROUPS:
        count = total(g)
        group = {"people": count}
        for m in MODELS:
            hit = total(m + "_" + g)
            group[m] = dict(tp=hit, recall=hit/(count or 1))
        result["groups"][g] = group
    if paired:
        pool = {m: times(r["pool_" + m + "_ns"] for r in rows) for m in ("v262", "newhl")}
        pool["speedup"] = pool["v262"]["totalMs"] / pool["newhl"]["totalMs"]
        result["paired"] = pool
    return result


def add_pool(out, rows, stamps):
    path = out / "pool.json"
    if not path.exists():
        print("No pool.json yet. Rerun summary after pool for paired times.", file=sys.stderr)
        return None
    pool = load(path)
    assert pool["identicalToSavedResults"] == len(rows) == 700
    cfg = pool["settings"]
    expected = {k: stamps["compare"][k] for k in ("weights", "js", "pipe")}
    expected.update(stamps["newhl"], threads=8, stride=1, repeats=1,
                    warmupId=rows[0]["id"], pool=digest(ROOT / "photo-pool.cjs"),
                    script=digest(HL / "parallel.cjs"))
    verify(cfg, expected, path)
    stamps["pool"] = cfg
    for j, (row, r) in enumerate(zip(rows, pool["rows"], strict=True)):
        verify(r, dict(id=row["id"], split=row["split"], i=row["index"],
                       first="hl" if j % 2 else "v262"), path)
        row["pool_first"] = "newhl" if r["first"] == "hl" else "v262"
        for key, model in (("v262", "v262"), ("hl", "newhl")):
            ns = r["ns"][key]
            assert isinstance(ns, int) and ns > 0
            row["pool_" + model + "_ns"] = ns
    return pool["results"]


def main(fresh, out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    fixed = load(LABELS)
    extra = load(fresh / "labels.json")
    assert [len(fixed["val8"]), len(fixed["check8"]), len(extra)] == [200, 300, 200]
    assert fixed["groups"] == ["small", "near", "seated", "standing"]
    ref = load(ROOT / "results/coco26.2.json")
    stamps = {
        "compare": dict(lanes=4, iou=.5, script=digest(HL / "compare.cjs"),
                        pipe=digest(HL / "pipe.cjs"), js=ref["settings"]["js"][1],
                        weights=ref["settings"]["weights"]),
        "fixed": dict(labels=digest(LABELS), csv={s: digest(ROOT / "corpus" / (s+".csv"))
                                                for s in ("val8", "check8")}),
        "fresh": dict(labels=digest(fresh / "labels.json"), csv={"fresh": digest(fresh / "fresh.csv")}),
        **{name: dict(executable=digest(p), bytes=p.stat().st_size) for name, p in BINS.items()},
    }
    sets = {"fixed": {k: fixed[k] for k in ("val8", "check8")}, "fresh": {"fresh": extra}}
    rows, totals = [], {}
    for split, labels in sets.items():
        chunk, totals[split] = collect(out, split, labels, stamps)
        rows.extend(chunk)
    assert len({r["id"] for r in rows}) == len(rows) == 700
    pool = add_pool(out, rows, stamps)
    batches = {"val8": rows[:200], "check8": rows[200:500], "fixed": rows[:500],
               "fresh": rows[500:], "combined": rows}
    results = {k: summarize(v, pool is not None) for k, v in batches.items()}

    for name, result in results.items():
        if name != "combined":
            source = totals["fresh" if name == "fresh" else "fixed"]
            key = "combined" if name == "fixed" else name
            for m in BINS:
                expected = source[m]["results"][key]
                for k, field in (("v262", "v262"), (m, "hl")):
                    verify({"images": result["images"], "people": result["people"],
                            **result[k]}, expected[field], (name, k))
                verify(result[m], {"speedup": expected["speedup"]}, (name, m))
            if name != "fresh":
                verify({"images": result["images"], "people": result["people"],
                        **result["v262"]}, ref["results"][key], name)
        if pool and name in ("fixed", "fresh", "combined"):
            expected = pool[name]
            assert expected["images"] == result["images"]
            for k, field in (("v262", "v262"), ("newhl", "hl")):
                verify(result["paired"][k], expected[field], (name, k, "pool"))
            verify(result["paired"], {"speedup": expected["speedup"]}, name)

    dest = out / "results"
    dest.mkdir(exist_ok=True)
    with (dest / "per-image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(settings=stamps, paired=pool is not None, results=results)
    (dest / "summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k: {m: v[m] for m in (*MODELS, "paired") if m in v}
                      for k, v in results.items() if k in ("fixed", "fresh", "combined")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    main(options.fresh, options.out)
