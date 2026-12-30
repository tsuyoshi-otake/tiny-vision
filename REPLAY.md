# tiny-vision 3K v8 の再現手順

> 現行版は [v11 の検証手順](REPLAY11.md) を参照してください。以下は [v8 のソース一式](https://github.com/tsuyoshi-otake/tiny-vision/tree/d221a777e9ae04d7f9d5a8a6d12e757ce3b455c3) を別の作業ディレクトリに展開して実行します。

作業用コピーのルートから Bash で実行する。再集計や再学習の出力で同名ファイルを更新するため、変更前の状態を Git で確認しておく。人物検出器の学習を扱い、人物マスク・車・顔の重みは配布版を固定して使う。

| 目的 | 実行する節 | 追加データ |
|---|---|---|
| 配布重みとデモを再構築し、保存済みの予測を検算 | 1 | 不要 |
| v8 の候補採点を学習、調整 | 1、2、3 | COCO train2017 の指定写真と注釈 |
| 不採用の追加学習も再現 | 1、2、3、4 | 上記と追加写真 |
| 写真を読み直して独立評価 | 1、2、4の写真準備、5 | 上記と評価用写真 |
| YOLO11n-seg と再比較 | 1、6 | COCO val2017 の指定写真と ONNX ファイル |

## 1. 写真を使わずに照合する

Linux、Python 3.12、NumPy、Node.js 24、GNU coreutils を使用。最初の検査は展開直後に行う。以降は入力データや環境により記録が変わる。

```bash
set -eu
sha256sum --quiet -c SHA256SUMS
python -B train/export8.py ref/n10.bin experiments/head/m0-20.bin -.05 .4 2 40 100 0 190 120 88
node build.cjs
sha256sum --quiet -c results/frozen.sha256
python -B eval/verify8.py
node eval/runtime.cjs
node --test track/test.cjs
python -B eval/paired.py
python -B eval/failures.py
python -B eval/stats.py
python -B eval/threshold.py
python -B bench/compare.py
python -B bench/times.py
```

`export8.py` は本体1,887バイトと採点部360バイトを読み、採点部末尾の2バイトにしきい値と輪郭の係数を書き、統合用の7バイトを追加する。人物検出は合計2,254バイト。残りの重み772バイトを連結した `release/vision-3k-v8.bin` の SHA-256 は `27f04ec70c2937e132226d47cd035d3b911b9e016927a9e87e26dc73a768fef0`。検算では枠の対応を再計算し、画像ごとに保存した交差・和の画素数からマスク IoU を集計する。マスク自体を再推論するには第5節または第6節を使う。

サンプル付き HTML が手元にある場合、別途 `node demo/unpack.cjs /path/to/tiny-vision-3k-v8.html` の後に `node build.cjs` を実行すると、渋谷の8場面を含めて再構築できる。`node build.cjs --blank` ならサンプルを取り込まない。

## 2. 学習用写真と環境を用意する

[BASELINE.md](BASELINE.md) の第1節で環境変数、COCO の初期区分、v7 の追加学習用区分 `train7nc` を準備する。配布版の本体を使う場合は、Penn-Fudan・渋谷・動画フレームの小節を省略できる。本体そのものの再学習では同ページの全節が必要。以下は同じ Bash セッションで作業用の空ディレクトリを設定する例。

```bash
export T7=/tmp/tv-v8
export T5="$T7/new" T6="$T7/v7"
unset PHASES VIEWS DETECTOR PATCHES POST_NAME POST_ROOT POST_FEATURES
mkdir -p "$T5" "$T6"
cp ref/{a9.pth,n10.pth,n10.bin} "$T7/"
```

配布版の再現には同梱した `n10.bin` を使う。異なる本体を試すときは出力先を分け、古い `.done`、`.ready`、`views*.json` が残ったディレクトリを使い回さない。

## 3. 採点モデルと格子の統合を再現する

```bash
BASE_BIN="$T7/n10.bin" bash train/miner8.sh
python -B train/joint8.py --root "$T6" --out "$T6/joint.bin"
sha256sum "$T6/joint.bin" experiments/head/m0-20.bin
node train/dev8.cjs ref/patch2.bin,-.6,1.5 "$T6/joint.bin,-.05,.4" > "$T7/devn.log"
```

`miner8.sh` は画像ごとに最大350候補を作る。学習用の `train5`、`crowd`、`train6`、`neg6`、`train7nc` を各3分割し、別途、調整用の4区分を処理する。各分割の `.feat` には候補の108特徴と付帯情報、`.vec` には画像領域の224特徴を保存する。処理は1分割ずつ進める。

`joint8.py` が学習に使った候補は98,196件で、うち12,250件が正例。乱数シード2026、20エポック、背景区分 `neg6` の損失の重みは0.25。108入力の中間層4ユニットと224入力の線形項を同時に学習し、学習データの共分散を使って各4ビット係数を選ぶ。CPU、数値ライブラリ、画像の復号などにより再学習結果に差が出ることがある。

続いて、配布した人物検出器で格子ごとの出力を作り、開発用の人物写真449枚と背景写真180枚で統合方法を選び直す。本体・採点部を自分で学習した値に置き換える場合は、別の作業コピーで第1節の `export8.py` に学習後の2ファイルを指定し、`node build.cjs --core` を実行してから下記の `experiments/head/n10-joint.bin` を `person/detector.bin` に変更する。

```bash
bash train/multi8.sh joint experiments/head/n10-joint.bin
T7="$T7/joint" node train/pool.cjs > "$T7/joint/pool.log"
T7="$T7/joint" node train/peer8.cjs > "$T7/joint/peer.log"
T7="$T7/joint" node train/calviews.cjs
python -B eval/threshold.py
```

`experiments/phase.log`、`pool.log`、`peer.log` に調整記録を収録した。最後のログの列は格子数、座標の重み指数、枠の統合 IoU、近傍の寄与、高さ補正、内部しきい値、人物写真の F1、背景の枠も誤検出に加えた F1、正検出、誤検出、検出のあった背景写真数、背景の枠数。選んだ行は `2 1 0.4 1.2 -0.4 0.9 78.763 76.601 586 112 34 42`。内部しきい値0.90を API の標準値0.70に合わせて得点を移動する。この調整に独立評価の写真は含めない。

## 4. 追加学習した別案 y14 を追試する

### 写真の準備

v7 までの確認用区分を再現し、追加写真の重複を検査する。追加の3,200枚は [train8nc の利用条件](corpus/TRAIN8NC.md) を確認して使用する。配布版の学習には使わなかったが、独立確認でも重複除外の対象になる。

```bash
python -B corpus/check7.py --fetch --train-csv corpus/train7nc.csv --workers 8
python -B corpus/check7.py --verify --train-csv corpus/train7nc.csv
python -B corpus/train8nc.py --fetch --workers 8
python -B corpus/train8nc.py --verify --workers 4
```

### 別案の学習

第3節の `miner8.sh` が完了し、`$T6` に n10 の候補が残っている状態で実行する。

```bash
bash train/dataset8.sh crowd train6 neg6 train5 train7nc train8nc
THREADS=3 python -B train/eight.py x 12 a9 .0022 0
THREADS=3 python -B train/eight.py y 14 x12 .0012 1
bash train/fity8.sh y14
```

`a9.pth` を起点に12エポック追加学習し、次の14エポックでは量子化を模擬した。新しい本体で候補を作り直し、採点器の転用と再学習の両方を比較した。単一格子での調整用 F1 の最大値は、再学習した採点器を使った y14 が77.382%、n10 に第3節の採点器を組み合わせた場合が78.373%。後者を採用した。記録は `experiments/bodies/native.log` と `experiments/devn.log` を参照。

## 5. v7 と v8 を独立評価する

第1節の配布版と第4節の写真準備までのデータを使う。学習・調整・過去評価で使用した写真を除外し、同じ順位表で重複分だけ補充する。`check8` は重複した画像 ID 278029 を1件除いて300枚・412件、人物注釈のない `bgtest8` は150枚。元の写真が取得できない場合は CSV 記載の SHA-256 に一致するコピーが必要。

```bash
python -B corpus/check8.py --fetch --workers 8
python -B corpus/check8.py --verify --workers 4
sha256sum --quiet -c results/frozen.sha256
python -B eval/check.py
for v in v7 v8; do
  node eval/run.cjs "$v" check8
  node eval/empty.cjs "$v"
done
REUSE=1 node eval/run.cjs strict check8
REUSE=1 node eval/empty.cjs strict
python -B eval/paired.py --extract
python -B eval/failures.py
python -B eval/stats.py
python -B eval/verify8.py
node build.cjs
```

`strict` は v8 の統合後のスコアが1.20以上の枠を残して対応とマスクを再計算する。`REUSE=1` を省けば画像から推論し直せる。第2節で Penn-Fudan と渋谷も準備した場合、`python -B eval/baseline.py` の後、各版について `node eval/run.cjs v8 penn` と `node eval/run.cjs v8 shibuya` の版名を変えて再測定できる。これらは過去の確認用区分で、独立評価とは別に集計する。

## 6. COCO val2017 の同じ200枚で YOLO11n-seg と比較する

[比較条件と ONNX の説明](bench/YOLO11.md) を参照。第1節の環境に Pillow、OpenCV、ONNX Runtime CPU 版、Node.js 用の `sharp` と curl を用意する。比較用写真だけ取得して両者を再測定できる。

```bash
export PEOPLE_ROOT=/tmp/peopledata TEACH=/tmp/teach
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset RGBA
mkdir -p "$PEOPLE_ROOT" "$TEACH" /tmp/t8/yolo
curl -fL --retry 3 https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n-seg.onnx -o /tmp/t8/yolo/yolo11n-seg.onnx
echo 'f2616a376c3999dfecad4e1e4488c7a2729edf1c74081e74fdc9bdff4a1d6547  /tmp/t8/yolo/yolo11n-seg.onnx' | sha256sum -c -
python -B corpus/val8.py
python -B eval/check.py
node bench/rgba.cjs
node eval/run.cjs v7 val8
node eval/run.cjs v8 val8
python -B bench/yolo11.py
node bench/speed.cjs
node bench/fullscreen.cjs
python -B bench/yolo11.py --timing
python -B bench/compare.py --extract
python -B bench/times.py
node build.cjs
```

第5節までの全写真が揃っていれば `python -B corpus/verify_val.py --full` で過去の写真との重複も再検査できる。出力は `results/comparison.csv` と `results/val8-groups.csv`、全画面のマスク生成まで含めた時間は `results/times.csv`。時間測定は他の計算処理が終わってから順に実行する。中央値と95パーセンタイルは環境に依存する。

渋谷のサンプル付き HTML を第1節で展開している場合は、`python -B bench/gallery.py` で YOLO11 の比較表示用データを計算し、`node build.cjs` で再度組み込める。画像がない SDK では不要。
