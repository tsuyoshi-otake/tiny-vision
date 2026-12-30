"""CPU benchmark for the fixed 640 x 480 COCO YOLO11n-seg ONNX export."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter_ns

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
W, H = 640, 480
CONF, NMS = 0.25, 0.70


def model_info(path):
    """Count the graph's raw initializer payloads without a dependency on onnx."""
    buf = path.read_bytes()

    def varint(i):
        value = 0
        for shift in range(0, 70, 7):
            b = buf[i]
            i += 1
            value |= (b & 127) << shift
            if b < 128:
                return value, i
        raise ValueError("Invalid protobuf varint")

    def fields(i, end):
        while i < end:
            tag, i = varint(i)
            wire = tag & 7
            if wire == 2:
                size, i = varint(i)
                stop = i + size
            elif wire == 0:
                _, stop = varint(i)
            else:
                stop = i + {1: 8, 5: 4}[wire]
            if stop > end:
                raise ValueError("Truncated protobuf")
            yield tag >> 3, i, stop
            i = stop

    graph = next((i, j) for tag, i, j in fields(0, len(buf)) if tag == 7)
    initializers = [(i, j) for tag, i, j in fields(*graph) if tag == 5]
    # TensorProto.raw_data = 9. Do not assume that other exports store every tensor this way.
    sizes = [j-i for span in initializers for tag, i, j in fields(*span) if tag == 9]
    return dict(sha256=hashlib.sha256(buf).hexdigest(), file_bytes=len(buf),
                initializers=len(initializers),
                initializer_bytes=sum(sizes) if len(sizes) == len(initializers) else None)


def session(path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    run = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    if ([x.shape for x in run.get_inputs()] != [[1, 3, H, W]] or
            [x.shape for x in run.get_outputs()] != [[1, 116, 6300], [1, 32, 120, 160]]):
        raise ValueError("Expected the 640 x 480 COCO segmentation export")
    return run


def letterbox(rgba):
    h, w = rgba.shape[:2]
    ratio = min(W / w, H / h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (W-rw)//2, (H-rh)//2
    image = np.full((H, W, 3), 114, np.uint8)
    rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
    image[top:top+rh, left:left+rw] = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
    x /= 255
    return x, (w, h, rw/w, rh/h, left, top)


def candidates(output):
    # The 80 class scores already include confidence. There is no objectness channel.
    rows = output[0].T
    rows = rows[(rows[:, 4] >= CONF) & (rows[:, 4:84].argmax(1) == 0)]
    xy = rows[:, :2].astype(np.float64)
    wh = rows[:, 2:4].astype(np.float64)
    lo, hi = xy - wh/2, xy + wh/2
    areas = wh.prod(axis=1)
    order = np.argsort(-rows[:, 4], kind="stable")
    while order.size:
        i, rest = order[0], order[1:]
        yield lo[i], hi[i], float(rows[i, 4]), rows[i, 84:]
        side = np.minimum(hi[i], hi[rest]) - np.maximum(lo[i], lo[rest])
        inter = np.maximum(0, side).prod(axis=1)
        order = rest[inter <= NMS * (areas[i] + areas[rest] - inter)]


def project(output, proto, geometry):
    w, h, sx, sy, left, top = geometry
    proto = proto[0]
    _, ph, pw = proto.shape
    mask = np.zeros((h, w), np.uint8)
    boxes = []
    for lo, hi, score, coefficients in candidates(output):
        x, y = np.clip((lo - (left, top)) / (sx, sy), 0, (w, h)).tolist()
        x1, y1 = np.clip((hi - (left, top)) / (sx, sy), 0, (w, h)).tolist()
        boxes.append([x, y, x1-x, y1-y, score])
        # A pixel belongs to the box if its center lies in the half-open rectangle.
        l, t, r, b = (math.ceil(a-.5) for a in (x, y, x1, y1))
        if r <= l or b <= t:
            continue
        logits = (coefficients @ proto.reshape(32, -1)).reshape(ph, pw)
        # Inverse sampling removes padding and scales the logits in one interpolation.
        gx = ((np.arange(l, r, dtype=np.float32)+.5)*sx + left)*(pw/W) - .5
        gy = ((np.arange(t, b, dtype=np.float32)+.5)*sy + top)*(ph/H) - .5
        tile = cv2.remap(logits, *np.meshgrid(gx, gy), interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        mask[t:b, l:r] |= tile > 0
    return boxes, mask


def predict(run, rgba):
    tensor, geometry = letterbox(rgba)
    output, proto = run.run(None, {"images": tensor})
    return project(output, proto, geometry)


def iou(box, g):
    x, y, w, h = box[:4]
    u, v, s, t = (g[k] for k in "xywh")
    area = max(0, min(x+w, u+s)-max(x, u)) * max(0, min(y+h, v+t)-max(y, v))
    return area / ((w*h+s*t-area) or 1)


def evaluate(row, boxes, mask, truth):
    seen = set()
    fp = ignored = 0
    for b in boxes:
        match, high = None, .5
        for i, g in enumerate(row["gt"]):
            overlap = iou(b, g)
            if i not in seen and overlap >= high:
                match, high = i, overlap
        if match is not None:
            seen.add(match)
        elif any(iou(b, g) >= .5 for g in row.get("ignore", [])):
            ignored += 1
        else:
            fp += 1
    # A box ignored for detection still participates in the full-image mask.
    valid = truth != 255
    inter = np.count_nonzero(valid & (truth != 0) & (mask != 0))
    union = np.count_nonzero(valid & ((truth != 0) | (mask != 0)))
    return dict(key=row["key"], n=len(row["gt"]), tp=len(seen), fp=fp, ignored=ignored,
                inter=int(inter), union=int(union), boxes=boxes)


def summarize(rows):
    tp, fp, n, ignored, inter, union = (sum(r[k] for r in rows)
                                        for k in ("tp", "fp", "n", "ignored", "inter", "union"))
    return dict(tag="yolo11", set="val8", images=len(rows), n=n, tp=tp, fp=fp, fn=n-tp,
                all=tp+fp+ignored, precision=tp/max(tp+fp, 1), recall=tp/max(n, 1),
                F1=2*tp/max(tp+fp+n, 1), IoU=inter/max(union, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/tmp/t8/yolo/yolo11n-seg.onnx"))
    parser.add_argument("--eval-dir", type=Path, default=Path(os.getenv("TEACH", "/tmp/teach"))/"eval")
    parser.add_argument("--rgba-dir", type=Path, default=Path("/tmp/t8/rgba"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    out = args.output or Path("results") / ("yolo11-timing.json" if args.timing else "yolo11-val8.json")
    info = dict(model_info(args.model), onnxruntime=ort.__version__, opencv=cv2.__version__,
                numpy=np.__version__, threads=1, confidence=CONF, nms=NMS)
    print(json.dumps(info), flush=True)
    run = session(args.model)
    records = json.loads((args.eval_dir/"val8.json").read_text())
    if args.timing:
        records = records[:30]
    if not records:
        raise ValueError("Empty benchmark")
    results = []
    for row in records:
        key = row["key"]
        h, w = row["height"], row["width"]
        rgba = np.fromfile(args.rgba_dir/(key+".rgba"), np.uint8).reshape(h, w, 4)
        if args.timing:
            if not results:
                for _ in range(3):
                    predict(run, rgba)
            start = perf_counter_ns()
            predict(run, rgba)
            elapsed = (perf_counter_ns() - start) / 1e6
            results.append(dict(key=key, ms=elapsed))
        else:
            boxes, mask = predict(run, rgba)
            raw = np.fromfile(args.eval_dir/(key+".raw"), np.uint8)
            if raw.size not in (h*w, h*w + 2048*len(row["gt"])):
                raise ValueError("Unexpected mask length for "+key)
            results.append(evaluate(row, boxes, mask, raw[:h*w].reshape(h, w)))
    if args.timing:
        times = np.array([r["ms"] for r in results])
        metrics = dict(tag="yolo11", set="val8", images=len(results), warmup=3,
                       mean_ms=float(times.mean()), median_ms=float(np.median(times)),
                       p95_ms=float(np.percentile(times, 95)))
    else:
        metrics = summarize(results)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(dict(metrics=metrics, rows=results, info=info),
                              separators=(",", ":"), allow_nan=False))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
