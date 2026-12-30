"""Audit the complete v4 candidate pool using only the official annotation and public CSVs."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from split import ROOT, valid

HERE = Path(__file__).resolve().parent
LICENSES = {4, 5, 7, 8}
ANN_SHA = "7fc1549d934547c470384d8a207c38707ca33fc016d00e33b795e408603af83e"


def stream(path, key):
    # Walk the actual JSON array. Do not rely on the order of fields in each entry.
    decoder = json.JSONDecoder()
    with path.open(encoding="utf8") as f:
        marker = '"' + key + '":'
        buf = ""
        while marker not in buf:
            chunk = f.read(65536)
            if not chunk:
                raise ValueError(key)
            buf = buf[-len(marker):] + chunk
        buf = buf.split(marker, 1)[1].lstrip()
        assert buf.startswith("[")
        buf, pos = buf[1:], 0
        while True:
            if len(buf)-pos < 65536:
                buf, pos = buf[pos:] + f.read(131072), 0
            while pos < len(buf) and buf[pos] in ", \n\t\r":
                pos += 1
            if buf[pos:pos+1] == "]":
                break
            try:
                row, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                more = f.read(131072)
                if not more:
                    raise
                buf, pos = buf[pos:] + more, 0
                continue
            yield row


def ids(name):
    with (HERE / (name + ".csv")).open(encoding="utf8") as fp:
        return [int(r.get("image_id") or r["excluded_id"]) for r in csv.DictReader(fp)]


def audit():
    path = ROOT / "person.json"
    with path.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == ANN_SHA
    licenses = {r["id"]: r["license"] for r in stream(path, "images")}
    assert len(licenses) == 118287
    eligible = set()
    for count, ann in enumerate(stream(path, "annotations"), 1):
        if valid(ann) and any(len(poly) >= 6 for poly in ann["segmentation"]):
            eligible.add(ann["image_id"])
    assert count == 262465
    pool = {i for i in eligible if licenses[i] in LICENSES}

    # Verify v4's ordered 150+400 before accounting for any later use.
    def rank(i):
        return hashlib.sha256(f"tiny-vision-v4-two-independent-splits-v1/{i}".encode()).digest()
    early = set().union(*(ids(k) for k in ["manifest", "extra", "check3", "prefetched9"]))
    assert len(early) == 1590
    assert sorted(pool - early, key=rank)[:550] == ids("dev4") + ids("check4")

    groups = {
        "initial_pool_and_training": "manifest train5 train6 train7nc train8nc neg6",
        "additional_development": "dev4 dev5 bgdev6 heldDev10",
        "prior_evaluations": "extra check3 check4 check5 check6 check7 check8 check9 val8 empty5 bgtest6 bgtest7 bgtest8 bgtest9",
        "prefetch_excluded_by_v4": "prefetched9",
        "duplicates": "excluded7nc excluded_rgb7nc excluded8nc excluded8",
        "pose_reservations": "poses10",
        "frozen_v10": "check10 bgtest10 supplement10",
    }
    used, counts = set(), {}
    for label, files in groups.items():
        block = set().union(*(ids(name) for name in files.split()))
        assert not used.intersection(block), label
        used.update(block)
        counts[label] = len(pool.intersection(block))
    assert sum(counts.values()) + len(pool-used) == len(pool)
    held = set(ids("check10"))
    assert held <= pool and len(held) == counts["frozen_v10"] == 85
    return dict(images=len(licenses), annotations=count, eligible_v4=len(pool),
                accounted_for=counts, remaining_v4=len(pool-used),
                outside_v4_by_license_before_content_checks=dict(sorted(Counter(
                    licenses[i] for i in eligible-used-pool).items())))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to retain the audit checks.")
    print(json.dumps(audit(), indent=2))
