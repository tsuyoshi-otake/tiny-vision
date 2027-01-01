"""Learn a 60-byte classifier for the union of all three streams."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tail27"))
from rank import train, ious, DIM


def batches(rows, file, digest):
    for row in rows:
        info = json.loads(file.readline())
        assert info["id"] == row["id"] and info["hash"] == digest
        rect = np.array(info["boxes"], float)
        if not len(rect):
            continue
        x = np.frombuffer(file.read(len(rect)*4*DIM), "<f4").reshape(len(rect), DIM)
        def overlap(key):
            gt = [[b[k] for k in "xywh"] for b in row[key]]
            return ious(rect[:, :4], gt).max(1, initial=0)
        best = overlap("gt")
        ok = (overlap("ignore") < .5) | (best >= .5)
        # Discount repeated views of one object. Keep a soft localization
        # target near the IoU boundary. No development annotations are read.
        votes = (ious(rect[:, :4], rect[:, :4]) >= .5).sum(1)
        wt = np.maximum(1, votes)**-.5
        wt[rect[:, 5] == 0] *= 2.
        if row["gt"] and not any(b["standing"] for b in row["gt"]):
            wt *= .4
        y = .8*(best >= .5) + .2*np.clip((best-.35)/.30, 0., 1.)
        yield x[ok], y[ok], wt[ok]
    assert not file.read()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["manifest", "cache", "head", "output"]:
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    rows = json.loads(args.manifest.read_text())
    assert len(rows) == 1366 and sum(len(r["gt"]) for r in rows) == 4874
    with args.cache.open("rb") as f:
        data = list(batches(rows, f, hashlib.sha256(args.head.read_bytes()).hexdigest()))
    x, y, wt = [np.concatenate(a).astype(float) for a in zip(*data)]
    blob = train(x, y, wt)
    assert len(blob) == 60
    args.output.write_bytes(blob)
    print(json.dumps(dict(samples=len(y), positives=int((y >= .5).sum()),
                          sha256=hashlib.sha256(blob).hexdigest())))
