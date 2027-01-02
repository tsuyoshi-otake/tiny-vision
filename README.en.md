# tiny-vision 5K v26.4 HL

**Languages:** [日本語](README.md) · English

Detect people in photos and videos, and show the count and bounding boxes. For video, each person gets a temporary ID for tracking. **The model is 5,000 bytes.** Processing runs in the browser, so your chosen images and footage are not sent to a server.

[Live demo](https://tsuyoshi-otake.github.io/tiny-vision/) · [Standalone HTML](release/tiny-vision-5k-v26.4.html) · [JavaScript](release/tiny-vision-5k-v26.4.js) · [Weights](release/vision-5k-v26.bin) · [Verification steps](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/REPLAY.md) · [Terms and attribution](#terms-and-attribution)

**In v26.4, we revised how much extra searching to do on still photos.** With Heuristic Learning (HL), we learned rules that pick an efficient search order from image features. v26.2’s CNN and weights are unchanged; on 540 COCO images, detection boxes, scores, labels, and output order all match. During video playback and with the camera, detection and tracking still use the lighter settings.

| Item | Result |
|---|---|
| Weights and detection settings | 5,000 / 5,000 B ([size breakdown](#weights-and-detection-settings-breakdown)) |
| Photo detection F1 | **58.17%** on the [fixed 500 images](#results-on-500-images), **23.33%** on the [additional 40 images](#detection-accuracy)—same as v26.2 in both cases |
| Comparison with YOLO11n-seg | tiny-vision **59.63%**, YOLO11n-seg **81.38%** on the [fixed 200 images](#comparison-with-yolo11n-seg) |
| Photo detection in the browser | **28.9% faster** on average in Chromium synchronous runs, from 833 ms to 593 ms (18 images, [measurement conditions](#processing-speed)) |
| Runtime | Browser and Node.js. Falls back to JavaScript when WebAssembly SIMD is unavailable |

The 5,000 B includes weights, in-model detection settings, a decode header, format identifier, checksum, and reserved space. [HL learned search rules](#hl-learned-search-rules) live in the inference JavaScript. JavaScript (including WASM) is 218,906 B; with the model, 223,906 B. Standalone HTML including the UI is 297,388 B. Image and working memory sizes are separate.

Our own code is MIT-licensed; the bundled model is for non-commercial research. See [terms](#terms-and-attribution).

## Try in the browser

1. Open the [live demo](https://tsuyoshi-otake.github.io/tiny-vision/). Detection starts on the Shibuya sample video.
2. To try photo detection, pick a sample photo or pause the video. Choose your own photos or videos with “Open image or video,” or drop them on the page. “Camera” requires permission.
3. If missed detections or false positives bother you, adjust these settings:

| Setting | Effect |
|---|---|
| Prioritize photo accuracy | Re-runs detection on CPU for photos and paused video. Off restores v25.3-style processing |
| Extra detection to reduce misses | Re-searches image edges and people overlapping others. Available for photos and paused video |
| Box re-check: Standard | Checks whether another person sits beside someone already found |
| Box re-check: Prefer distant / crowded | Keeps more candidates for small or adjacent people. Also increases false positives |
| Person detection threshold | “Suppress false positives 1.20” reduces false positives; “Standard 0.70” reduces misses |
| Detect with WebGPU | Switches to the GPU. Automatically falls back to CPU when the GPU is unavailable |

For the mixed (併用) mode on CPU, turn on “Prioritize photo accuracy” and “Extra detection to reduce misses,” set box re-check to “Standard,” and threshold to 0.70. Choosing WebGPU or changing these options uses v25.3-style detection. When SIMD is unavailable but WebGPU works, WebGPU is selected first. Compare speed via “ms / detection” below the video.

Video numbers are temporary IDs for motion tracking. They can swap after pass-by or occlusion. People briefly lost are shown with a dashed outline for up to 0.2 s and are not counted.

For offline use, save and open the [standalone HTML](release/tiny-vision-5k-v26.4.html). Sample photos and videos are not embedded in the standalone HTML.

## Detection accuracy

We ran v26.4 on 540 images each via WASM, AVX2, and AVX-512 paths and compared against the [v26.2-matched detection log](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/parity/results/outputs.jsonl.gz). All three paths matched on every image. For 90 of those images we re-ran v26.2, v26.3, and v26.4 and confirmed agreement in both synchronous and up-to-8-parallel modes.

| Evaluation set | Ground-truth people | True detections | False positives | Misses | v26.2 F1 | v26.4 F1 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 500 images | 1,992 | 945 | 312 | 1,047 | 58.17% | 58.17% |
| Additional 40 images | 86 | 14 | 20 | 72 | 23.33% | 23.33% |

The additional 40 images reuse [30 with people and 10 background images chosen in v26.3](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/holdout263/README.md). Seventy-two of eighty-six people were missed; accuracy varies greatly by image. This release validates compatibility and speed. See [per-image aggregates](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/results/per-image.csv) and the [legacy 500-image evaluation](results/coco26.2.json). Past measurements are used for the comparison settings below.

### Comparison with YOLO11n-seg

We scored 794 non-crowd people at least 32 px tall on a fixed 200 images from COCO val2017. Detections are matched one-to-one to the best ground-truth box with IoU ≥ 0.50, in descending score order. Conditions differ from official COCO mAP.

| Setting | True detections | False positives | Misses | Precision | Recall | Detection F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Photo standard (mixed mode)** | 390 | 124 | 404 | 75.88% | 49.12% | **59.63%** |
| v25.3 standard | 388 | 128 | 406 | 75.19% | 48.87% | 59.24% |
| Prefer distant / crowded | 393 | 154 | 401 | 71.85% | 49.50% | 58.61% |
| No re-check | 388 | 144 | 406 | 72.93% | 48.87% | 58.52% |
| Threshold 1.20 | 328 | 76 | 466 | 81.19% | 41.31% | 54.76% |
| Video playback | 314 | 60 | 480 | 83.96% | 39.55% | 53.77% |
| YOLO11n-seg | 647 | 149 | 147 | 81.28% | 81.49% | 81.38% |

On the fixed 200 images, true detections rose by 2 vs v25.3 and false positives fell by 4. The F1 gap is +0.396 points; a 95% interval from image-level paired bootstrap is −0.187 to +1.014 points. These 200 images alone cannot prove whether there is a real gain.

“Video playback” applies the same light playback settings to still photos. [YOLO11n-seg for comparison](bench/YOLO11.md) uses score floor 0.25 and NMS IoU 0.70; we scored [saved predictions](results/yolo11-val8.json) the same way. YOLO weights are not bundled.

### Results on 500 images

1,992 people on the fixed 200 plus another 300 from COCO train2017.

| Setting | True detections | False positives | Misses | Precision | Recall | Detection F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Photo standard (mixed mode)** | 945 | 312 | 1,047 | 75.18% | 47.44% | **58.17%** |
| v25.3 standard | 938 | 319 | 1,054 | 74.62% | 47.09% | 57.74% |
| Prefer distant / crowded | 953 | 370 | 1,039 | 72.03% | 47.84% | 57.50% |
| No re-check | 937 | 341 | 1,055 | 73.32% | 47.04% | 57.31% |
| Threshold 1.20 | 774 | 179 | 1,218 | 81.22% | 38.86% | 52.56% |
| Video playback | 729 | 131 | 1,263 | 84.77% | 36.60% | 51.12% |

On 500 images vs v25.3 standard, true detections increased by 7 and false positives decreased by 7. F1 difference is +0.431 points (95% interval +0.024 to +0.856). Per-photo F1 rose on 24 images, fell on 14, and was unchanged on 462. The fixed 200 and extra 300 were used in past experiments; intervals are not corrected for picking comparisons across multiple models.

On [150 background photos without person annotations](train/tail27/results/mix-bgtest8.json), mixed mode falsely detected 82 boxes on 52 images; v25.3 standard 83 boxes on 52 images; prefer distant / crowded 88 boxes on 55 images.

### Challenging scenes

On the same 500 images, true detections for small people (height 32–74 px) rose from 190 to 196 (out of 739; recall 26.52%). Among those, people with width÷height above about 0.674 were 16 of 257 (6.23%) in both settings.

The table below is a breakdown under **v25.3 standard**, kept for comparison. One person may appear in multiple rows.

| Condition | Subjects | Detected | Recall |
|---|---:|---:|---:|
| Small people (height 32–74 px) | 739 | 190 | 25.71% |
| Large people (height ≥ 60% of image) | 300 | 243 | 81.00% |
| Likely seated people | 123 | 60 | 48.78% |
| People touching image edge | 295 | 103 | 34.92% |
| People with ≥ 3 joints occluded | 255 | 82 | 32.16% |
| People overlapping another (box IoU ≥ 0.10) | 615 | 207 | 33.66% |
| Both of two adjacent people detected | 607 pairs | 198 pairs | 32.62% |

Misses remain common for distant small people, people clipped at the edge, and overlapping people. Photos skew toward standing people, so scenes with only seated people are not fully evaluated. We also publish [full results by condition](results/pose11-summary.csv) and [edge, occlusion, and adjacency results](results/groups11-summary.csv).

## Processing speed

### v26.4 vs v26.2 comparison

Average detection time per image. The same images were processed in three versions, excluding decode and drawing. Speedup is vs v26.2.

| Run conditions | Photos | v26.2 | v26.3 | v26.4 | Speedup |
|---|---:|---:|---:|---:|---:|
| Chromium 143 · synchronous | 18 | 832.8 ms | 675.8 ms | **592.6 ms** | **28.9%** |
| Node.js · synchronous | 90 | 854.3 ms | 817.8 ms | **476.9 ms** | **44.2%** |
| Node.js · up to 8 parallel | 90 | 402.4 ms | 352.5 ms | **236.4 ms** | **41.2%** |

**The public demo uses the browser WASM build.** Chromium in the table is synchronous measurement; the demo may also use Web Workers depending on environment. We did not measure speedup for playing video or the camera.

Node.js v26.4 numbers use Linux x86-64 AMD EPYC 9V74 with the [optional AVX-512 add-on](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/REPLAY.md). Total CPU time across all threads at up to 8 parallel dropped from 1,246.4 ms to 913.9 ms per image on average (−26.7%). Grid points scanned in synchronous runs fell 19.5% over 90 images combined.

The 90 images are 50 from the fixed set plus the additional 40, taken every 10 from the start. Chromium used every 5th of these 90 for 18 images. On a shared host we pinned parts of some runs to separate logical CPUs and re-ran segments interrupted by low memory.

[Browser logs](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/results/time-browser.json) · [Node.js logs](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/results/native-summary.json) · [Verification and reproduction](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/REPLAY.md)

<details>
<summary>Past benchmarks (before v26.2)</summary>

### Node.js: v26.1 parallel vs v26.2

We resized four Shibuya photos to 640 px and 960 px width and re-measured v26.1 and v26.2 on the same inputs. Reusing workers in v26.2 yielded **average 56.0% faster at up to 8 parallel, 33.1% at up to 4 parallel**. All detection outputs matched.

| Image width | v26.1 parallel | v26.2 up to 4 parallel | v26.2 up to 8 parallel | Speedup at up to 8 |
|---|---:|---:|---:|---:|
| 640 px | 1,916 ms | 1,076 ms | 842 ms | 56.1% |
| 960 px | 3,801 ms | 2,748 ms | 1,676 ms | 55.9% |
| All 8 conditions | 2,858 ms | 1,912 ms | 1,259 ms | 56.0% |

**First runs also pay worker startup.** With a new pool on the first pass of each input, average time was 2,268 ms at v26.2 up to 8 parallel vs 3,190 ms for v26.1 (28.9% faster). Individual photos can be slower.

On shared Intel Xeon Platinum 8573C with 8 logical CPUs, Node.js 24.24.0 and WebAssembly SIMD. Timing is from decoded RGBA until detection returns, including image transfer. The table is arithmetic mean of 8 conditions × 3 runs. Variance from load is high; median of 24 paired speedups on same input and pass order was 54.3% at up to 8 parallel. Speed varies by browser and device.

### Chromium when opening photos

The same 8 conditions were run 3 times each in Chromium 158; boxes, scores, and output order from detection workers all matched. The table shows results after first startup on a station-front photo. HTTP comparison served standalone HTML from the test environment.

| How opened | v26.1 | v26.2 | Mean time speedup | Median of 24 paired speedups |
|---|---:|---:|---:|---:|
| Served over HTTP | 2,280 ms | 749 ms | 67.2% | 67.2% |
| Open standalone HTML directly | 2,642 ms | 940 ms | 64.4% | 67.1% |

First station-front photo only: HTTP 1,715 ms → 1,290 ms (−24.8%), direct open 1,925 ms → 1,455 ms (−24.4%). First-run timings are single samples.

Opening standalone HTML directly, the old build had the browser refuse auxiliary workers and ran serially. v26.2 generates child-worker URLs per worker. In this benchmark, right after the first photo in v26.2 we confirmed 8 workers for both HTTP and file open. [Browser measurements and first-run logs](results/browser26.2.json)

### Compute and CPU time

| Total for 8 conditions once each | v26.1 parallel | v26.2 up to 8 parallel | Reduction |
|---|---:|---:|---:|
| CNN scan count | 2,915 | 2,915 | 0.0% |
| Convolution multiply count | 66,323,245,056 | 64,862,418,240 | 2.2% |
| Head feature evaluations | 4,405 | 1,850 | 58.0% |

Input resolution and scan count were kept. Convolutions skip leading zero-padding and products that do not affect edge outputs. Multiplies count input×weight products after Winograd transforms. Head scoring drops candidates that cannot meet the bar even at maximum boost.

Average CPU time per image summed over all threads: v26.1 5,704 ms; v26.2 with worker reuse 4,528 ms at up to 4 parallel, 4,328 ms at up to 8 parallel (−24.1% CPU at up to 8 when reusing). Creating a new pool each time raised first-pass average CPU from v26.1’s 5,862 ms to 8,186 ms at up to 8 parallel.

Demo and CLI parallelize standard CPU photo detection when input is ≥ 128,000 pixels, SIMD and worker threads are available, and logical CPU count ≥ 4. Serial if memory is known below 4 GB; up to 4 parallel if unknown or 4–8 GB; up to min(logical CPUs, 8) at 8 GB+. The browser terminates idle auxiliary Workers after 15 s from the last job.

Synchronous API `run()` is serial. In serial mode one transform can be skipped when results cannot change from other candidates; parallel mode does not wait for this to get transforms sooner. More parallelism uses more working memory at once.

[All measurements](results/speed26.2.json) · [Reproduction and how compute is counted](REPLAY26.2.md) · [v26.1 measurements](results/speed26.1.json) · [v26.1 speedups and references](REPLAY26.1.md)

### Pre-adoption experiment (v26.0 vs v25.3)

In [second CPU benchmark](train/tail27/results/all-times.json), mixed-mode photo time per image was about 7.6× v25.3 at median. AMD EPYC 9V74, Node.js 24.24.0, WebAssembly SIMD; same 10 images spaced from a dev set. One warmup image; excluding load and decode. Reference values from a few photos on experimental code.

| Per photo | Median | Mean |
|---|---:|---:|
| Mixed mode | 2,124 ms | 1,976 ms |
| v25.3 | 280 ms | 411 ms |

### Legacy speed (v25.3)

v25.3 measured on Windows 11 with Ryzen 7 9700X and GeForce RTX 4060 Ti. Different CPU and images from the experiment above.

| Task | CPU (SIMD) | WebGPU |
|---|---:|---:|
| Photos (long edge 640 px, mean of 60, Node.js) | 115–157 ms | — |
| One video frame (long edge 640 px, mean of 200, Node.js) | 16–21 ms | — |
| Demo 3 photos (long edge 960–1,008 px, Chrome 159) | 241–267 ms | 426–479 ms |
| Demo video playback (8 s × 3, median, Chrome 159) | 13–17 ms | 25–32 ms |

Width varies by run and photo. Same math can take longer under other PC load. On this PC, CPU was faster than WebGPU. [All measurements](results/speed25.3.json) and [method](REPLAY25.3.md#速度).

Demo video starts at long edge 512 px and adjusts between 384–640 px from processing time. Between detections, [frame motion](demo/motion.js) corrects [box positions](demo/playback.js). In Chrome playback, detection ran 13–14/s and boxes drew ~60/s; no dropped frames over 1,201 frames in six runs.

We did not measure speed on smartphones or Safari.

</details>

## How it works

**HL chooses photo search order**

On 180 development images we compared [13 feature types and 62,652 rules](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/results/search.json). 32-bit integer multiply overflow picks 128 locations on the image; left–right brightness differences set extra-detection order. In synchronous runs, up to two searches are skipped only when remaining searches cannot change person accept/reject. In parallel, higher-priority searches start first.

Candidate pruning and reuse of shared intermediates are combined. On 180 dev images, per-image search order vs the best fixed order under the same skip rules saved about 0.95% of grid points. [Implementation and measurement details](https://github.com/tsuyoshi-otake/tiny-vision/blob/eae6d71e52154443fa31891908fda3e0d09aefc6/hl/sprint/README.md)

**From detection to tracking**

1. **Build features** — From image luminance, compute per-cell distributions such as contour orientation.
2. **Find people** — At multiple scales, a 3-bit small CNN locates people. [Additional detectors](person/scale.js) trained on different data share the first layer.
3. **Re-search for misses** — On photos, also search on [horizontally compressed images](person/coverage.js), [edge-mirrored and 2× upscaled images](person/context.js), and [slightly rotated upscale](person/detail.js).
4. **Select candidates** — Rescore with [head and shoulder contours](person/head.js), [agreement across scans](person/filter20.js), and [relation to nearby people](person/peers22.js). [Overlapping candidates](person/overlap24.js) are kept only when judged to be a neighbor.
5. **Cross-check photo candidates** — Mixed mode runs up to four extra passes when the base detector finds people: varied min height, horizontal compression, flip, upscale, etc. Uses a [detector-B output layer sharing B’s features](train/wide26/README.md), cross-checking seven candidate streams. If base detection has ≥ 3 people, [additionally adopt](train/tail27/mix.cjs) detector-B candidates that barely overlap existing boxes.
6. **Track** — On video, match prior-frame people and assign temporary IDs and trails.

Heavy compute runs in [Rust WebAssembly SIMD](person/kernels). A [JavaScript version](person/grid.js) is the reference and runs without SIMD. WebGPU is [person/video-gpu.js](person/video-gpu.js).

## Using from JavaScript

On Node.js, after `npm install`, load v26.4 inference JavaScript and shared weights as follows. Legacy `require('.')` and `node cli.cjs samples/station.webp` remain on v26.2 for reproduction.

```js
const fs = require('node:fs')
const TinyVision = require('./release/tiny-vision-5k-v26.4.js')
const model = new TinyVision(fs.readFileSync('release/vision-5k-v26.bin'))

// rgba is row-major top-left, 4 bytes per pixel
const people = model.run(rgba, width, height)
```

Each result is a box with `x, y, w, h` (pixels, origin top-left), `score`, and `label`. In mixed mode, `score` reflects cross-check order; added boxes may have negative values. Filtering returned boxes with `score >= 0.70` removes those adds. See also an [example including image load](example.cjs).

| Option | Effect |
|---|---|
| (omit) | Photo standard (mixed mode) |
| `{ mix: false }` | v25.3 photo processing |
| `{ verify: 'support' }` | Prefer distant / crowded |
| `{ verify: false }` | Skip box re-check |
| `{ threshold: 1.20 }` | Suppress false positives (default 0.70) |
| `{ extended: false }` | Skip extra detection |
| `{ fast: true }` | Video playback |
| `{ fast: true, crowds: false }` | Playback without crowded-scene extra detection B |
| `{ minHeight: 64 }` | Target person height; default 64, minimum 24 |
| `{ time: seconds }` | Enable tracking; adds `id` and `trail` (up to 20 recent points) |

If threshold or min height differ from defaults, re-check is not standard, or extra detection is off, v25.3 processing is used. Call `model.reset()` when switching videos to clear tracking history. `new TinyVision(bytes, { simd: false })` disables SIMD and uses plain JavaScript.

### Parallel photo processing in Node.js

For multiple photos in sequence under standard settings, you can [reuse workers](release/photo-pool-v26.4.cjs). One pool processes one image at a time. Do not mutate input RGBA until processing completes.

```js
const { createPool } = require('./release/photo-pool-v26.4.cjs')
const bytes = require('node:fs').readFileSync('release/vision-5k-v26.bin')

async function detectPhotos(frames) {
  const pool = createPool(bytes)
  const results = []
  try {
    for (const { data, width, height } of frames) {
      results.push(await pool.run(data, width, height))
    }
    return results
  } finally {
    await pool.close()
  }
}
```

### Using WebGPU

WebGPU detects photos with the same method as v25.3. The example below falls back to the same CPU path if the GPU is unavailable.

```js
const gpu = new TinyVision.VideoGPU(model)
try {
  const boxes = await gpu.photo(rgba, width, height, { threshold: 0.70 })
  console.log(boxes)
} catch {
  console.log(model.run(rgba, width, height, { mix: false }))
} finally {
  gpu.destroy()
}
```

For video, call `await gpu.run(rgba, width, height)` once per frame on the same instance. The [demo](demo/app.js) runs inside a Web Worker and retries failed GPU frames on CPU.

<!-- model-bytes -->
## Weights and detection-settings breakdown

[Weight file](release/vision-5k-v26.bin) total is **5,000 / 5,000 B**. Remaining **0 B**.

Weights & coefficients 4,815 B + detection settings 168 B + header · identifier · checksum 16 B + reserved 1 B = **5,000 B**

Offsets are from file start 0, inclusive. Compressed size is bytes read when decoding each section. The first 4,805 B decode in one block.

| Offset | Purpose | Compressed | Stored content |
|---:|---|---:|---|
| 0–7 | Compression header | 8 B | 4 B initial state for adaptive rANS and 4 B CRC-32 over expanded data |
| 8–344 | Base conv layer 1 | 337 B | 1,080 coefficients at 3 bits each → 405 B if packed |
| 345–749 | Base conv layer 2 | 405 B | 1,152 coefficients at 3 bits → 432 B |
| 750–1138 | Base conv layer 3 | 389 B | 1,152 coefficients at 3 bits → 432 B |
| 1139–1523 | Base conv layer 4 | 385 B | 1,152 coefficients at 3 bits → 432 B |
| 1524–1653 | Base conv layer 5 | 130 B | 384 coefficients at 3 bits → 144 B |
| 1654–1791 | Base conv scales and biases | 138 B | Pre-compress 5 layers × 8 groups × 4 B = 160 B; each value 16-bit float |
| 1792–1821 | Base conv output layer | 30 B | Pre-compress 30 B; 40 4-bit coeffs for person score and box geometry plus 10 B scale/bias |
| 1822–2029 | Candidate scoring | 208 B | Pre-compress 4 × 60 B = 240 B; each group 108 4-bit coeffs plus scale, bias, output coeffs |
| 2030–2135 | Contour and color scoring | 106 B | Pre-compress 118 B; 224 4-bit coeffs = 112 B, plus scales etc. 6 B |
| 2136 | Detection threshold | 1 B | 1 B adjusting base detection score floor |
| 2137 | Reserved | 1 B | Unused 1 B still counts toward file size |
| 2138–2149 | Candidate merge and correction | 12 B | Pre-compress 13 B; merge settings 7 B, size/fast-path correction 6 B |
| 2150–2168 | Wide pose and distant scene | 19 B | Pre-compress 23 B; horizontal shrink and bottom correction 12 B, distant search 11 B |
| 2169–2202 | Upscale, edges, adjacency | 34 B | Pre-compress 42 B; upscale 14 B, edge pad 15 B, multi-scan agreement 13 B |
| 2203–2268 | Edge and adjacent re-score | 66 B | Pre-compress 68 B; 48 8-bit coeffs plus 20 B scale/correction |
| 2269–2800 | Missed-candidate re-score | 532 B | Pre-compress 627 B; spatial 51, contour 448, color 112 8-bit coeffs plus 16 B scale/bias |
| 2801–2824 | Extra-scan settings | 24 B | Pre-compress 25 B; rotation, 6 scales, candidate merge, etc. |
| 2825–2980 | Extra detector A layer 4 | 156 B | Delta vs same base layer; 1,152 coeffs at 3 bits → 432 B |
| 2981–3024 | Extra detector A layer 5 | 44 B | Delta vs base layer 5; 384 coeffs at 3 bits → 144 B |
| 3025–3065 | Extra A scales and biases | 41 B | Pre-compress 2 layers × 8 × 4 B = 64 B; 16-bit floats |
| 3066–3080 | Extra A output layer | 15 B | Pre-compress 30 B; 40 4-bit coeffs plus 10 B scale/bias |
| 3081–3377 | Extra detector B layer 3 | 297 B | Delta vs A layer 3; 1,152 coeffs at 3 bits → 432 B |
| 3378–3663 | Extra detector B layer 4 | 286 B | Delta vs A layer 4; 1,152 coeffs at 3 bits → 432 B |
| 3664–3744 | Extra detector B layer 5 | 81 B | Delta vs A layer 5; 384 coeffs at 3 bits → 144 B |
| 3745–3809 | Extra B scales and biases | 65 B | Pre-compress 3 layers × 8 × 4 B = 96 B; 16-bit floats |
| 3810–3824 | Extra B output layer | 15 B | Pre-compress 30 B; 40 4-bit coeffs plus 10 B scale/bias |
| 3825–3967 | Extra A re-score | 143 B | Pre-compress 165 B; 45 spatial etc. and 108 candidate-feature 8-bit coeffs, 12 B scale/bias |
| 3968–4098 | Extra B re-score | 131 B | Pre-compress 165 B; same structure as A re-score |
| 4099–4440 | Head and shoulder scoring | 342 B | Pre-compress 372 B; 320 orientation and 40 strength 8-bit coeffs, 12 B scale/bias |
| 4441–4456 | Photo and video detection settings | 16 B | Pre-compress 18 B; search/merge 6 B, head boost 3 B, video scale/range 4 B, candidate limits 5 B |
| 4457–4461 | Near head and distant correction | 5 B | Pre-compress 7 B; head boost strength/start/slope 3 B, distant boost and size/count baseline 4 B |
| 4462 | Base box size correction | 1 B | Shared coeff reflecting extra A/B width and height |
| 4463–4465 | Crowded-photo distant search | 3 B | Pre-compress 4 B; count/scale conditions 2 B, adoption criteria and foot alignment boost 2 B |
| 4466–4513 | Distant-candidate re-score | 48 B | Pre-compress 54 B; 45 context/appearance and 46 head terms, 8 B scale/bias |
| 4514–4515 | Crowded extra detector B | 2 B | Pre-compress 2 B; when base ≥ 3 people, raise candidate cap to 32 |
| 4516–4517 | Extra A overlap handling | 2 B | Pre-compress 2 B; overlap keep-highest (IoU 0.47) and add penalty (0.40) |
| 4518–4632 | Base box re-check coeffs | 115 B | Pre-compress 135 B; 55 appearance/spatial, 32 agreement with 4 streams, A/B feature mean/diff 48 |
| 4633–4640 | Re-check scale and bias | 8 B | Two 32-bit floats, 4 B each; stored as 8 B |
| 4641–4645 | Re-check conditions | 5 B | Pre-compress 7 B; near height 60%, standard adoption 20%, edge margin 2%, protected score 1.70, distant/crowded height 75 px, mean baseline −1.00, adoption 30% |
| 4646 | Re-score when base detection is empty | 1 B | Pre-compress 1 B; tolerance 0.40×100 when re-scoring normal candidates |
| 4647–4714 | Distant/crowded extra scoring | 68 B | Pre-compress 84 B; 84 8-bit coeffs for position, head/body, surroundings, agreement with four streams |
| 4715–4722 | Extra scoring scale and bias | 8 B | Two 32-bit floats, 4 B each |
| 4723–4730 | Distant/crowded re-score conditions | 8 B | Pre-compress 10 B; height 75 px, tolerance 0.40, base 3 people, adoption 30% and 35%, mix 50%, height correction 90 px and 50 px, score bounds −6 and 4 |
| 4731 | Small people and false-positive re-check on photos | 1 B | Pre-compress 2 B; min 2 people to re-score small; 35% adoption for weak head/surround base boxes |
| 4732–4734 | Crowded handling during video playback | 3 B | Pre-compress 3 B; extra A scale interval 2, base count 3 for adoption, score window 0.20 vs base |
| 4735–4794 | Overlapping-appearance re-score | 60 B | Pre-compress 74 B; 34 box position/score terms and 8 terms each for agreement with five streams |
| 4795–4802 | Overlap re-score scale and bias | 8 B | Two 32-bit floats, 4 B each |
| 4803–4804 | Add neighbor box conditions | 2 B | Pre-compress 3 B; adoption 20%, candidate/base overlap cap 0.55, post-recheck vs base agreement floor 0.90 |
| 4805–4808 | Mixed-mode format identifier | 4 B | T27M |
| 4809–4838 | B extra output layer | 30 B | 40 4-bit coeffs plus 10 B scale/bias |
| 4839–4868 | Photo candidate generation and accept rules | 30 B | Output ratio and count, four transforms, cross-check and add conditions |
| 4869–4995 | Photo candidate scoring | 127 B | 115 8-bit coeffs, 8 scales, 4 B bias |
| 4996–4999 | Mixed-mode checksum | 4 B | CRC-32 of first 4,996 B |
| | **Total** | **5,000 B** | |

The first 4,805 B is the model for video and legacy photos. The last 195 B is for photo re-scoring. The top 7 bits of each of four flip settings also encode conditions for adding candidates.

Bytes 0–3 are initial state, 4–7 CRC-32, 8–4804 adaptive rANS bitstream. Expanded 5,334 B total is CRC-32 checked. To change settings, edit expanded values and re-compress.

With extra detection on for photos and paused video and box re-check “Standard,” candidates with base-box overlap (IoU) ≥ 0.36 and < 0.55 are examined. After re-check, if a box remains with IoU ≥ 0.90 to a base box and is judged a neighbor, the original box is kept and an additional box is added.

Convolution coefficients omit parts recoverable by horizontal flip. The 3-bit column is size if coefficients were packed raw. Expanded data uses a dedicated compression format for conv coefficients.

Extra detector A searches multiple scales including small people. B is trained with more seated and edge examples. A shares base layers 1–3; B shares 1–2. Stored deltas are vs base weights for A and vs A for B.

Coefficients are predicted from decoded neighbors and differences are reversibly compressed. For 8-bit re-score coeffs, signed differences use 4-bit frequency updates on the high nibble; low nibble and 32-bit scales/biases keep full precision.

Tracking needs 0 B extra weights. JavaScript, WebAssembly, images, video, and working memory are outside the distribution binary. Lookup tables built at startup use 10,280 B per runtime for faster inference.

<!-- /model-bytes -->

### HL learned search rules

**HL learned search rules are not in the model’s 5 KB (5,000 B).** They are not in the 168 B “detection settings” above; they are in [inference JavaScript](release/tiny-vision-5k-v26.4.js) (218,906 B).

| Range counted in release JavaScript | UTF-8 size |
|---|---:|
| Full `photoOrder` function computing horizontal brightness difference and returning search order | **287 B** |
| Of which, order selector `(sum>>>7)<=26?[1,4,2,3]:[1,2,4,3]` | **33 B** |
| Of which, threshold `26` and two orders `[1,4,2,3]`, `[1,2,4,3]` | **20 B** (2+9+9) |

20 B is part of 33 B; 33 B is part of 287 B. The full function counts from leading `function` through closing `}`, including spaces and newlines. [Release build](demo/build264.cjs) measures the same ranges; [demo size breakdown](https://tsuyoshi-otake.github.io/tiny-vision/#model-size) shows them too.

## Build and test

Use Node.js 24 or newer. To refresh the v26.4 public demo, from the repo root run:

```sh
npm install
node demo/build264.cjs --pages
```

The [release build](demo/build264.cjs) runs the v26.2 build and sample checks, then bundles the verified v26.4 engine. Outputs standalone HTML to `release/` and the sample demo to `public/`. Omit `--pages` for standalone HTML only.

`npm run build`, `npm run pages`, and `npm test` are for v26.2 reproduction. `npm run pages` alone resets `public/` to v26.2—use the commands above for publication.

Run `npm run kernels` only when changing SIMD code. Requires Rust and the `wasm32-unknown-unknown` target. We publish [v26.2 verification](REPLAY26.2.md) and [mixed-mode training/evaluation](train/tail27/README.md). Older versions are documented in each `REPLAY*.md`.

## Terms and attribution

**Our source code is released under the [MIT License](LICENSE).** When using, modifying, or redistributing detection, tracking, or training scripts, retain copyright notices and license text.

**The bundled trained model is for non-commercial research.** Training included non-commercial-licensed photos. This applies if you use standalone HTML or JavaScript embedding the model as-is. For commercial use of the code, supply weights trained on data appropriate to your use case.

Photos, videos, datasets, and third-party code have their own terms. Sources and licenses below.

| Photos used for training and tuning | License and list |
|---|---|
| 2,400 images for additional detector training | [CC BY-NC 2.0](corpus/TRAIN7NC.md) |
| 1,120 images for extra detector training | [CC BY 2.0](corpus/TRAIN15.md) |
| 1,113 images from COCO train2017 | [Training procedure and list](REPLAY14.md#追加学習を再現する) |
| 250 photos without person annotations | [List](corpus/neg6.csv) |
| 617 images for threshold tuning | [COCO dev photos](REPLAY12.md#v12で加えた2つの分類器の学習) |

- Mixed mode used 1,117 of 2,233 images (1,113 [CC BY-NC 2.0 photos chosen from a 3,200-image ledger](corpus/pose14train.py) plus 1,120) for the extra output layer; the remaining 1,116 plus 250 background images trained scorers. We publish [image split procedure](train/wide26/lists.py).
- [Core detector training](BASELINE.md) · [Training procedure](REPLAY.md) · [COCO and other sources](corpus/SOURCES.md) · [MOT and YOLOv8n-seg used for initial teacher labels](teach/LABELS.md). External model weights are not bundled.
- [Penn-Fudan Pedestrian Database](https://www.cis.upenn.edu/~jshi/ped_html/) (Wang, Shi, Song, Shen, ACCV 2007). [Distribution used](https://github.com/HAI4831/PennFudanPed/tree/b82b1155caa370e5c69150238ecff472bd172cab/PennFudanPed) includes extra labels for small people. Also [OpenCV vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi).
- Demo video from Japan Travel Rec; photos by Hyppolyte de Saint-Rambert and Dick Thomas Johnson. See [credits, licenses, and edits](samples/CREDITS.md). Shibuya material is for experiments and smoke tests, not the accuracy metrics above.
- Legacy car detection in the repo used [UIUC Image Database for Car Detection](https://cogcomp.seas.upenn.edu/Data/Car/); face classification used features derived from part of [FairFace](https://github.com/joojs/fairface) (Kärkkäinen & Joo, WACV 2021, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).