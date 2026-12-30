# tiny-vision 5K v14 の検証と学習

## 配布物と保存済みの検出枠を確認する

リポジトリのルートで実行します。Node.js 24.22.3、Python 3.12、NumPy 2.3.5、GNU coreutils を使いました。画像の再取得は不要です。

~~~bash
set -eu
sha256sum --quiet -c SHA256SUMS
npm run build
npm test
npm run pages
node eval/pages.cjs
sha256sum --quiet -c results/v14-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[固定200枚の判定基準](README.md#yolo11n-segとの比較) はv13と同じです。全姿勢のF1は [pose11-summary.csv](results/pose11-summary.csv) の val8 を使用します。各予測JSONの先頭にある metrics は旧来の立位条件の集計です。YOLO11n-segの保存済みの枠は比較専用で、追加学習に使っていません。

## 頭の特徴に与える重みを比較する

追加走査で得た候補のうち、既存の強い人物枠とのIoUが0.36未満の枠を再判定します。[頭部の特徴量](person/head.js) は輪郭の方向を表す320値と強さを表す40値です。人物枠の上部で位置や大きさを変えた5か所の最高スコアを H とします。H は確率ではありません。既に検出した人のスコアには手を加えません。

| [実験名](eval/model.cjs) | 追加スコア | 上限 |
|---|---|---:|
| v14off | 0 | 0 |
| v14 | 0.20 × min(2, max(0, H − 0.80)) | 0.40 |
| v14strong | 0.65 × min(3, max(0, H)) | 1.95 |

上表の3条件で変わるのは追加スコアの式です。強い設定では加点を始める位置と上限も変えています。どの設定でも頭部の反応が弱い場合の減点はありません。全身の再判定値に0.65と表の値を加えた結果が0以上なら、0.70を加えて追加検出のスコアにします。追加枠同士はIoU 0.36以上を重複とし、高スコアの枠を優先します。追加走査は写真と動画停止時の標準設定で使います。

[頭部の見え方別の結果](results/head14.csv) は、COCOの鼻・両目・両耳のいずれかに可視の注釈がある人、位置だけ注釈された人、5点すべて未注釈の人を区別しています。これは人物の検出率です。頭の位置そのものの精度、手をつないでいるかどうかの推定精度は測っていません。手首が近いペアの定義は [v12の比較手順](REPLAY12.md) を参照してください。

[差の95%区間](results/pose11-intervals.csv) は、val8とcheck8の区分を保ち、同じ写真の2方式の出力を組にして、写真単位で5,000回復元抽出した値です。繰り返し評価した写真での参考値です。

## 写真から再計算する

[写真の用意](REPLAY12.md#coco-の写真から推論をやり直す) に従い、PEOPLE_ROOT、TEACH、RGBA を設定して、eval/groups11.py の --extract まで実行します。画像の処理には sharp 0.35.6 を使います。評価用JSONを上書きするため、新しい作業用コピーで実行します。

~~~bash
for version in v14 v14off v14strong; do
  node eval/run.cjs "$version" val8
  node eval/run.cjs "$version" check8
  node eval/empty.cjs "$version"
done
python -B eval/pose11.py
python -B eval/groups11.py
python -B eval/head14.py --pose-dir "$PEOPLE_ROOT/pose11" \
  results/{v13,v14off,v14,v14strong,yolo11}-val8.json \
  results/{v13,v14off,v14,v14strong}-check8.json --output results/head14.csv
python -B eval/paired11.py
node bench/rgba.cjs
node eval/visibility.cjs --v14 3 > /tmp/visibility14.json
cmp /tmp/visibility14.json results/visibility14.json
node bench/fullscreen.cjs --boxes v14
~~~

記録の作成時には共通部分を再利用しました。固定200枚、別の300枚、背景150枚について、保存済みのv13の通常出力を読み込み、各原画像からv14の追加候補と頭の特徴を計算しました。各画像につき1回計算した候補と特徴を3条件で共有し、配布コードの採点と統合を適用しています。上記コマンドはすべての処理を画像から実行します。標準設定で固定200枚の先頭30枚と、各条件と各区分から抜き出した例について、配布版の画像からの再推論で座標とスコアを照合しました。

## 追加学習を再現する

[COCO train2017の選定と利用条件](corpus/TRAIN8NC.md) を確認してください。1,113枚の学習写真は CC BY-NC 2.0、元のキーポイント注釈は CC BY 4.0 です。開発用の617枚は [v12の復元手順](REPLAY12.md) で準備します。追加学習用の写真と開発用の写真は、評価用の画像ID、写真ファイルのハッシュ、元のFlickr写真IDと照合します。写真は配布していません。渋谷の写真、動画、左右反転はこの比較から外しました。

Python 3.12、PyTorch 2.8.0 CPU、NumPy 2.3.5、SciPy 1.17.0、Pillow、Node.js 24、sharp を使用しました。PEOPLE_ROOT は絶対パスにして、COCO train2017の人物キーポイントJSONを person.json として置きます。次の処理は元の画像を取得します。作業用に数GBの空きが必要です。

~~~bash
set -eu
npm install --no-package-lock
python -B corpus/replay11.py --dev
python -B corpus/pose11.py --split dev11
python -B corpus/pose14train.py
python -B corpus/pose14train.py --verify
ROOT="$PWD"
S="$ROOT/train/scale14"
WORK=$(mktemp -d)
export THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$WORK"
node "$S/grids.cjs" train dev
python -B "$S/raw.py" train
python -B "$S/prep.py"
python -B "$S/fit14.py" atss
python -B "$S/export14.py" atss6
python -B "$S/passes.py" dev/atss6
node "$S/heads.cjs"
python -B "$S/headtrain.py" headtrain.f net/head.bin
node "$S/samples.cjs"
python -B "$S/rank.py" peaks.f net/peaks.bin
cmp net/atss6.suffix "$ROOT/person/scale.bin"
cmp net/head.bin "$ROOT/person/head.bin"
cmp net/peaks.bin "$ROOT/person/peaks.bin"
cd "$ROOT"
~~~

- [姿勢の再集計](corpus/pose14train.py) は以前収集できた1,113枚で画像順と注釈のハッシュを固定します。立位条件の正例2,070人を、非群衆で高さ32画素以上の4,419人に広げました。高さ32〜74画素は1,263人です。
- [正例の選び方](train/scale14/prep.py) は [ATSSの論文](https://arxiv.org/abs/1912.02424) と [著者の実装](https://github.com/sfzhang15/ATSS/blob/master/atss_core/modeling/rpn/atss/loss.py#L145-L184) を参考にしました。各縮尺で正解中心から近い最大9点を選び、IoUの平均＋標本標準偏差以上で正解内に中心がある仮の枠を正例とします。同じ格子点が競合すればIoUの大きい正解を選びます。全格子で4,419人中4,418人に正例が付きました。切り出した28,259窓から従来の中心と高さに基づく重み付きの学習目標を作ります。
- [6エポックの学習](train/scale14/fit14.py) では先頭3層を固定し、末尾2層と出力層だけを量子化しながら調整します。開発用の1,819人のうち、各画像でスコア上位350候補のどれかとIoU 0.50以上になった人数は、同じ切り出しで立位条件を使った場合1,448人、全姿勢で従来の選び方を使った場合1,520人、ATSSを使った場合1,543人でした。これは統合や最終判定の前の数です。比較には fit14.py の引数に standing と fixed を追加し、passes.py に dev/standing6 と dev/fixed6 を追加できます。学習用の候補抽出は各縮尺で最大80件、ブラウザーは最大60件です。
- [頭部の学習](train/scale14/heads.cjs) は、目・耳・鼻の見える点の平均を中心にした3,004人分の領域に位置や大きさをずらした3例ずつを加え、12,016件を正例にしました。背景と頭以外の部分から14,825件の負例を得ました。人物ごとに異なる頭の形や髪型を識別する機能はありません。
- [候補の再判定](train/scale14/rank.py) は開発用617枚で調整しました。9,250候補から採点対象外の25件を除いた9,225件、うち正例1,137件を使います。開発用での探索には保存した旧版の出力も使いました。配布用にはv13の同一写真の出力を再計算して使いました。CPUやライブラリの違いで丸め誤差や学習結果に差が出ることがあります。

## 動画を測る

FFmpeg 7.1.5、Python の Playwright と Chromium を使います。渋谷の同じ21フレームで各版を2回ずつ、実行順を入れ替えて測ります。ブラウザーでは再生8秒間の推論回数、補間を含む枠の位置更新、コマ落ちを分けて記録します。

~~~bash
node bench/shibuya14.cjs > /tmp/shibuya14.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

[通常再生と操作時](results/playback14.json) は上の2条件を順に並べたものです。[再測定](results/playback14-paired.json) は同じ動画を [v13](https://github.com/tsuyoshi-otake/tiny-vision/tree/919e84c86b3596e5db557af5c7b144621fb89a14) とv14で、v13・v14・v14・v13の順に通常再生しました。異なる版の公開フォルダーを測るときは bench/playback.py に --directory で指定できます。
