# Replaying the v15 grids and candidate classifiers

Start in the repository root. Use the Python, sharp and CPU versions in REPLAY14.md. Prepare the original train2017 subset (pose13.json) and development photos (pose11/dev11.json) as in REPLAY14.md. The additional set must be in $PEOPLE_ROOT/more.json with its original order and file paths. Use absolute paths for PEOPLE_ROOT and the working directory. If the v14 artifacts already exist, point WORK at that directory and skip the v14 lines.

~~~bash
set -eu
export THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S="$PWD/train/scale14"
F="$PWD/train/focus15"
WORK=$(mktemp -d)
cd "$WORK"

# v14 windows, dev grids and initial model
node "$S/grids.cjs" train dev
python -B "$S/raw.py" train
python -B "$S/prep.py"
python -B "$S/fit14.py" atss

# Mine additional examples using only q12 trained on the original windows.
python -B "$F/quality.py"
node "$F/grids.cjs"
python -B "$F/mine15.py"
python -B "$F/prep15.py"

# Start from net/atss6.bin and freeze two layers for the new grid.
python -B "$F/fit15.py" 2
python -B "$S/passes.py" dev/atss6 dev/focus2e10

# Fit both candidate classifiers and write net/rank.bin and net/deltas.bin.
node "$F/gen15.cjs"
python -B "$F/calibrate.py" d15atss6 d15focus2e10
python -B "$F/deltas.py"
~~~

The joint fit concatenates the original 28,259 windows and 31,190 new ones. The q12 model only determines which training negatives are sampled from the additional photos. Mining uses one thread. All other PyTorch commands above use two threads. The input order of the 94 original inference batches is recorded in batches.json so the convolution input shapes can be reproduced independently of download order. The crop RNG always follows more.json.

The released model uses both atss6 and focus2e10 in that order. Each has 15 clusters at most. The upper limit on the log-aspect regression before division by 2.25 is 1.35 for atss6 and 2.50 for focus2e10. The compact vector has 45 context and 108 cluster features. The two classifiers each occupy 165 bytes. The 372-byte head classifier is unchanged from v14.

gen15.cjs computes the v13 detections once per photo and shares them between branches. To reuse a saved v13 dev11 box file at the default 0.70 threshold, pass its absolute path as the only argument to gen15.cjs. Both routes use the same original dev11 pixels for feature extraction.

For the optional three-frozen-layer comparison run python -B "$F/fit15.py" 3 and python -B "$S/passes.py" dev/focus3e10. The grid suffix is 1,134 bytes with two frozen convolutions and 670 bytes with three. Reference hashes from the original run follow. Differences in CPU kernels or libraries can change rounding.

~~~bash
sha256sum -c <<'HASHES'
96eea572efdf1df7c79dfd7b098a4270ac883b6140f6a24b01036e3f4f872e0d  prep/inputs
74d989d2b2f60aafa4944124b0853e81ed7e4ac994f3b8139b525640d1b626b8  prep/atss
f0c8fd386971226f2b34045eb44b03e1cc0dc6d52b3f1e65bdec195abd32bb65  net/atss6.bin
63157acbb2f3ffee24c9af2099381ed4102b4af435dd7b1ecc465a9f524c2558  net/q12.bin
f631e87d16d9913a2a5f70b1a8d6acb164d3b6d0ca72008f0ec8a2b575e88578  more/inputs
aced49e93078a6443755b85fd010017d791267063f75e09453db2a15188a16f3  more/atss
b849f164f947c25a55c1696cddcd48e6af305c58d2aa7120472702b2f27dd197  net/focus2e10.bin
a77ba8850f5446c9e43064710002abe1e89153073eb51cd6eaf5dd5b0f0608ac  net/focus2e10.suffix
38ac212128e91c9231bfbfdf5253376af86c196f642274cc8d4251a49be3722d  d15atss6.f
e590a6ab459c178852dd6017ec25e5399891facb8d734a14b01ee8341f827b9a  d15focus2e10.f
9c0addd5e00651195bc59740363663417f0e0311aa03a494f27bd63be5251132  net/rank.bin
df462d2e6aa5ca391a756b608163bdb1d3f258020630fa1100a106418306e6f8  net/deltas.bin
HASHES
~~~
