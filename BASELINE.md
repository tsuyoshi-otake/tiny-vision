# v8 の人物検出器が使う v7 本体の学習手順

配布した v8 は、v7 の畳み込みネットワーク `n10.bin` を固定し、候補の採点と統合を改良した。[v8 の再現手順](REPLAY.md) からこのページを参照する。写真が必要な実験では第1節を実行する。畳み込みネットワークを学習し直すときだけ、第2〜4節も実行する。学習に使う写真は非商用研究用。

## 1. 環境と入力画像

SDK の作業用コピーのルートで、以下を同じ Bash セッションから実行する。Linux、Python 3.12、PyTorch 2.8.0 CPU 版、NumPy、SciPy、Pillow、OpenCV、Node.js 24、sharp、g++、curl、ffmpeg を使用する。`python` から `torch`、`numpy`、`scipy`、`PIL`、`cv2` を、Node.js から `sharp` を読み込めるようにする。画像と複数の特徴量キャッシュには数 GB 以上の空き領域を用意する。

`T5` は元の学習用領域、`T6` は候補と採点用特徴の保存先、`T7` は学習中の重みと補正後の領域の保存先。以下は空の書き込み可能なディレクトリを使う例。別のディスクを使う場合はこの3変数の値をまとめて変更する。

```bash
set -eu
export WORK=/tmp/ped TEACH=/tmp/teach PEOPLE_ROOT=/tmp/peopledata
export T5=/tmp/tv-base/input T6=/tmp/tv-base/cache T7=/tmp/tv-base/train
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset ADD BATCHES QAT LR BASE BASE_BIN PROCS POST_ROOT POST_FEATURES POST_NAME PATCHES MANIFEST_DIR
mkdir -p "$WORK" "$TEACH" "$PEOPLE_ROOT" "$T5" "$T6" "$T7/fixed" /tmp/ped_ann
```

### Penn-Fudan、渋谷と動画のフレーム

同梱の `n10.bin` を使って再採点を学習する場合、または COCO だけで評価する場合は、この小節を省略できる。

[使用した Penn-Fudan 配布版](https://github.com/HAI4831/PennFudanPed/tree/b82b1155caa370e5c69150238ecff472bd172cab/PennFudanPed) の `PNGImages` と `PedMasks` を `data/PennFudanPed/` に置く。渋谷の8場面は `street.webp` と `scenes/` の7枚を使用する。手元のコピーに画像がなければ、8場面入りのデモ HTML を `node demo/unpack.cjs デモのファイル名.html` で展開する。[OpenCV の vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi) は `/tmp/vstreet.avi` に用意する。

```bash
for k in 200 336 511 700; do
  ffmpeg -loglevel error -i /tmp/vstreet.avi -vf "select=eq(n\,$k)" \
    -frames:v 1 "/tmp/ped_ann/teach$k.png"
done
python teach/prepare.py
python teach/city.py
```

`$WORK/set.json` の `train` と `$WORK/extra.json` が学習に入る。`teach/city.py` は作業コピーの `scenes.json` も書き直す。

### COCO の分割を復元する

[初期データの取得手順](corpus/SOURCES.md) に従い、`corpus/` に移動して `person.json` の取得から `split.py`、`download.py`、`manifest.py` までを実行し、SDK のルートに戻る。初期1,224枚の順序は分割に必要なので `set.json` を並べ替えない。続いて [v6 までの分割](corpus/README.md) を作る。過去の独立確認用区分も重複除外と照合のために作成する。これらは学習にも閾値調整にも渡さない。

```bash
python corpus/extra.py
python corpus/check3.py
python corpus/check4.py
python corpus/check5.py
python corpus/audit5.py
python corpus/empty5.py
python corpus/check6.py
python corpus/audit6.py
```

`dev` だけは `$TEACH` から読む。`eval/baseline.py` の分割式で開発用49枚だけを取り出す。既に同じ `dev.json` があればこの処理は省略できる。

```bash
python - <<'PY'
import json, os
from pathlib import Path
rows = json.loads((Path(os.environ['PEOPLE_ROOT']) / 'set.json').read_text())
dev = [row for i, row in enumerate(rows) if i % 25 == 1]
assert len(rows) == 1224 and len(dev) == 49
(Path(os.environ['TEACH']) / 'dev.json').write_text(json.dumps(dev))
PY
```

### v7 での追加学習用写真を準備する

[train7nc の出典と利用条件](corpus/TRAIN7NC.md) を確認する。追加写真は COCO のライセンス番号2（CC BY-NC 2.0）に限定した2,400枚、対象人物の注釈は5,051件。必要な分割用モジュールは `corpus/` に同梱している。

```bash
python -B corpus/train7nc.py
python -B corpus/audit7nc.py
python -B corpus/replay7nc.py
```

## 2. 元の学習用領域を作る

同梱の v5 重みから学習画像の検出候補を作る。`mine.py` は各区分を3分割して `$T6` に `.raw` と `.jsonl` を出力する。`dense.cjs` はその3組をまとめて読み、人物の周辺、無作為な位置、v5 が高く採点した位置から領域を切り出す。`NO_PATCH=1` は v7 で使わない旧形式の切り出しを省く。

```bash
g++ -O3 -ffp-contract=off -march=native -shared -fPIC train/grid.cpp -o "$T6/grid.so"
BASE_BIN="$PWD/experiments/vision-3k-v5.bin" PROCS=2 NO_PATCH=1 \
  python train/mine.py train5:3 crowd:3 neg6:3 train6:3
for k in crowd train5 train6 neg6; do
  node train/dense.cjs "$k" 0 1
  python train/prepare.py "dense$k-0"
done
```

`crowd` には初期 COCO のうち、0始まりの添字で `i % 10 != 0` かつ `i % 25 != 1` を満たす写真を使う。`dense.cjs` はここに Penn-Fudan と渋谷・動画の学習分も追加する。`train5` と `train6` は人物を含む区分、`neg6` は人物注釈のない写真で、未注釈の人物が写っている可能性がある。

`$T5/densecrowd-0` など4組それぞれに、幅19×高さ25×15チャンネルの入力 `.bin`、画像と切り出し座標を記録した `.json`、11×11の各位置に人物らしさ、枠の補正値4個、学習対象を示す値を格納した FP16 の `.lab` ができる。次の補正にも元画像と `.json` が必要になる。

## 3. 共通の本体を学習する

```bash
THREADS=4 python train/pair.py p 32
FIXED="$T7/fixed" node train/fix.cjs
T5="$T7/fixed" THREADS=3 QAT=0 LR=.0028 python train/pair.py f 13 p17
```

1. `pair.py` は各層で8本のフィルターとそれらを左右反転した8本を使う。乱数シードは325、標準で1エポック164バッチ、1バッチ192領域。毎エポック終了時に重みの指数移動平均を `$T7` に保存する。分岐元は17エポック目の `p17.pth`。学習率の推移が総エポック数に依存するので、最初の引数は `p 32` のままにする。
2. 元の切り出しでは色差と画像内の位置を求める際に切り出し原点のずれが反映されていない。`fix.cjs` は元画像の座標でチャンネル10、11、13、14を計算し直し、`$T7/fixed` に補正済みの `.bin` と元の `.lab` を保存する。ここまで `T5` は元のディレクトリを指す。
3. `f` は補正済みの4区分で `p17.pth` から13エポック追加学習する。`QAT=0` で量子化を行わず、初期学習率を0.0028にする。ここで得た `f13.pth` が追加学習の出発点になる。

## 4. 非商用研究用の写真を加えた本体を学習する

```bash
T5="$T7/fixed" node train/nc.cjs train7nc 0 1
T5="$T7/fixed" python train/prepare.py densetrain7nc-0
bash train/extra.sh
```

`nc.cjs` は最初から `train/fixedgrid.js` を使う。対象人物ごとに2領域、画像ごとに無作為な2領域を加え、計14,902領域になる。追加分に v5 の候補生成や `fix.cjs` は不要。

`extra.sh` は `T5=$T7/fixed`、`ADD=densetrain7nc-0`、`THREADS=3` を設定し、従来の4区分と追加分を混ぜる。`f13.pth` から `QAT=0 LR=.0025` で9エポック学習して `a9.pth` を作る。続いて量子化を模擬しながら10エポック学習し、`n10.pth` を `packpair.py` で圧縮する。同梱の `n10.bin` は1,887バイト。

再学習では CPU や数値ライブラリにより重みや圧縮サイズが変わることがある。同梱した `ref/n10.bin` との一致は `cmp "$T7/n10.bin" ref/n10.bin` で調べられる。中間出力 `p17.pth`、`f13.pth` は `experiments/pair/`、`a9.pth`、`n10.pth` は `experiments/research/` にある。中間の学習から再開するときも、その段階に必要な領域の切り出しは先に済ませる。
