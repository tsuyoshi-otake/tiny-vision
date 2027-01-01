"""Reconstruct the COCO train2017 subset for the tiny-vision heuristic experiment.

Run in a separate data directory with Python 3 and curl. Supply --corpus pointing to
tiny-vision/corpus from the v26.2 source tree. For an offline
rebuild supply --person pointing to person_keypoints_train2017.json, then
--verify to check cached photos, or --labels-only to skip photos entirely.

COCO Consortium annotations (CC BY 4.0) are filtered and grouped by image.
Individual photo credits and URLs are in train8nc.csv (CC BY-NC 2.0),
train15.csv and neg6.csv (selected photos CC BY 2.0). Noncommercial study.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import urllib.request

ANNOTATION_URL = (
    "https://huggingface.co/datasets/merve/coco/resolve/main/"
    "annotations/person_keypoints_train2017.json?download=true"
)
ANNOTATION_SHA = "7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e"
LABEL_SHA = "ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076"
CSV_SHA = {
    "train8nc": "65cfdf5be4670895271ac59566113d081cf7bf639b4e6b8880d7991882c24847",
    "train15": "da83d07fb9a64260c4b555408d75e610c0f78328262130b25839647b087d8668",
    "neg6": "0ea353d22c871ce97b27c94d015f1f1befc45161bf4df2d6f9f2cd83e87ccc71",
    "check8": "fb94dd348ae7310397cc9517282d7e4ae206dcafc1591e7d03434b17e024f601",
    "val8": "ab5fcff137cbe0c63b2d2ee264c9a466505f2506af7511a37c89128a674355eb",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(corpus, name):
    p = corpus / (name + ".csv")
    if not p.exists():
        p = Path(name + ".csv")
    # Compare as text to allow Git checkouts with either LF or CRLF.
    text = p.read_text(encoding="utf-8")
    if CSV_SHA[name] not in {sha(text.encode()), sha(text.replace("\n", "\r\n").encode())}:
        raise ValueError(f"Wrong CSV digest for {p}")
    return list(csv.DictReader(text.splitlines()))


def choose(corpus):
    standing = read(corpus, "train8nc")[:850]
    mixed = read(corpus, "train15")
    background = [r for r in read(corpus, "neg6") if r["license_id"] == "4"][:100]
    # train15 is grouped by source criterion. Shuffle before taking a subset.
    random.Random(2602).shuffle(mixed)
    rows = []
    for i, row in enumerate(standing):
        rows.extend((row, mixed[i]))
        if i % 17 in (0, 8):
            rows.append(background.pop())

    reserved = read(corpus, "check8") + read(corpus, "val8")
    for key in (lambda r: r["image_id"], lambda r: r["sha256"],
                lambda r: r["flickr"].split("/")[-1].split("_")[0]):
        ids = {key(r) for r in rows}
        if len(ids) != 1800 or not ids.isdisjoint(key(r) for r in reserved):
            raise ValueError("Duplicate training photo or overlap with the 500 evaluation photos")
    return rows


def objects(data, name):
    # Decode one record at a time to avoid a large in-memory Python object graph.
    pos = data.index("[", data.index('"' + name + '":')) + 1
    decoder = json.JSONDecoder()
    while True:
        obj, pos = decoder.raw_decode(data, pos)
        yield obj
        if data[pos] == "]":
            return
        pos += 1


def make_labels(rows, person):
    if person:
        data = person.read_bytes()
    else:
        with urllib.request.urlopen(ANNOTATION_URL, timeout=180) as fp:
            data = fp.read()
    if sha(data) != ANNOTATION_SHA:
        raise ValueError("Wrong COCO training annotations")
    data = data.decode("utf-8")
    by_id = {int(r["image_id"]): dict(id=int(r["image_id"])) for r in rows}
    for im in objects(data, "images"):
        if im["id"] in by_id:
            by_id[im["id"]].update(width=im["width"], height=im["height"], gt=[], ignore=[])
    for ann in objects(data, "annotations"):
        if ann["image_id"] in by_id and ann["category_id"] == 1:
            ignore = ann["iscrowd"] or ann["bbox"][3] < 32
            by_id[ann["image_id"]]["ignore" if ignore else "gt"].append(ann["bbox"])

    labels = list(by_id.values())
    packed = json.dumps(labels, separators=(",", ":")).encode()
    if sha(packed) != LABEL_SHA:
        raise ValueError("Training labels do not match the fixed subset")
    tmp = Path("labels.json.tmp")
    tmp.write_bytes(packed)
    tmp.replace("labels.json")
    print("photos", len(labels), "positive", sum(bool(r["gt"]) for r in labels),
          "boxes", sum(len(r["gt"]) for r in labels),
          "ignored", sum(len(r["ignore"]) for r in labels), flush=True)


def download(row, verify):
    file = Path("data") / f"{int(row['image_id']):012d}.jpg"
    path = "/train2017/" + file.name
    if not row["url"].endswith(path):
        raise ValueError(f"Wrong split for {file}")
    if file.exists() and sha(file.read_bytes()) == row["sha256"]:
        return True
    if verify:
        return False
    hosts = ["https://s3.amazonaws.com/images.cocodataset.org",
             "http://images.cocodataset.org", "https://images.cocodataset.org"]
    for host in hosts + hosts[:2]:
        p = subprocess.run(["curl", "-fsSL", "--connect-timeout", "8", "--max-time", "28",
                            "--max-filesize", "8000000", host + path], capture_output=True)
        if not p.returncode and sha(p.stdout) == row["sha256"]:
            tmp = file.with_suffix(".tmp")
            tmp.write_bytes(p.stdout)
            tmp.replace(file)
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("../repo/corpus"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--verify", action="store_true", help="Check existing photos without downloading them")
    parser.add_argument("--labels-only", action="store_true")
    args = parser.parse_args()
    rows = choose(args.corpus)
    make_labels(rows, args.person)
    if args.labels_only:
        return
    Path("data").mkdir(exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(download, r, args.verify): r["image_id"] for r in rows}
        failed = []
        for i, task in enumerate(as_completed(tasks), 1):
            if not task.result():
                failed.append(tasks[task])
            if i % 50 == 0:
                print(i, "verified", i - len(failed), flush=True)
    if failed:
        raise SystemExit("Missing or invalid JPEGs for " + ", ".join(sorted(failed)))


if __name__ == "__main__":
    main()
