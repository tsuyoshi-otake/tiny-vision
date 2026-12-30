# Jointly trained PatchHead

The same v7 decoder handles this 360-byte model. The four 108-input tanh
neurons take 240 bytes, and the 224-input linear patch term plus threshold
and contour gain take 120 bytes. Extra view-fusion bytes, if used, are
separate. Each branch uses packed signed 4-bit weights and three half
precision coefficients per row.

Training optimizes both branches jointly with binary cross-entropy and Adam.
After folding input standardization into the affine parameters, a coordinate
search minimizes the expected squared error of each quantized projection
under its training covariance. No auxiliary statistics ship in the model.

## Reproduction

Using Python with NumPy and SciPy, run from this directory. Set T8 to the
directory containing postfeat.cjs outputs (.feat, .vec) for three shards each
of train5, crowd, train6, neg6 and train7nc.

```sh
export T8=/mnt/t8/v7
python fit_joint.py --root "$T8" --out repeat.bin
cmp repeat.bin post.bin
```

Training read 98,196 kept candidates and 12,250 positives from the n10
cache. Defaults are seed 2026, 20 epochs, 0.25 loss weight on neg6.
Re-tune threshold and contour gain when changing backbones.

## Single-view development comparison

POST_ROOT points to the project with person/ and mask/. Node needs sharp.
The four .raw and .jsonl development pairs must be in T8. The first command
creates four .dev files locally. Rebuild them after changing the caches,
mask, or feature extraction.

```sh
POST_ROOT=/path/to/v7 node development.cjs
python assess.py post.bin
python assess.py /path/to/v7/person/post.bin
```

The fixed line uses the two stored calibration bytes. The tuned line searches
a grid to maximize mean F1 over the 449 person photos and the same photos
plus 180 background negatives. For a new backbone, pass those selected values
to fit_joint.py with --threshold and --strength.

| Single unshifted view | Dev F1 | F1 with negatives | TP | FP | Extra FP on negatives |
|---|---:|---:|---:|---:|---:|
| Original v7 head, 240 B | 77.376% | 74.629% | 578 | 126 | 55 |
| Joint head, 360 B | 77.717% | 75.115% | 572 | 110 | 51 |

Model selection and calibration both used these development splits. Scores
exclude shifted-grid fusion. The comparison combines a larger head, joint
training, and the updated training corpus.

An optional two-unit fit uses 240 bytes, matching the size of the old
head. It scored 77.719% and 74.793% respectively with TP 586, FP 132
and 59 additional background detections. The four-unit fit is preferred
for fewer false positives. The two-unit training command is below.

```sh
python fit_joint.py --root "$T8" --out compact.bin --units 2 --threshold -.45 --strength .8
```
