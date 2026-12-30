# tiny-vision 3K v11.1 の検証手順

リポジトリのルートから実行します。配布物の再構築と採点の検算には画像もネットワークも不要です。再集計や時間計測で同名のファイルを更新するので、最初に配布状態を検査します。

## 記録名と再現できる版

| 記録名 | 条件 | 重み |
|---|---|---|
| `v11plus` | v11.1 の写真の初期設定。「見逃しを減らす追加検出」オン | [2,825バイト](release/vision-3k-v11.bin) |
| `v11wide` | v11.0 の写真の初期設定 | [2,783バイト](ref/vision-3k-v11.0.bin) |
| `v11` | 追加検出オフ。API では `{ extended: false }` | v11.1 と v11.0 で共通の処理 |
| `v11fast` | 動画再生時の高速設定。API では `{ fast: true }` | v11.1 と v11.0 で共通の処理 |

通常のしきい値は0.70です。`v11plus1.2` と `v11wide1.2` は、各版の保存済みの検出枠からスコアが1.20未満の枠を除いて再採点した結果です。

[eval/model.cjs](eval/model.cjs) は現行の JavaScript に `v11wide` のときだけ v11.0 の重みを渡し、旧版の追加検出を再現します。旧版の HTML、JavaScript、検証手順一式は [v11.0 のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/e8b451f28724c04060db326d761b10bec05ad7cc) にあります。

## 配布物と保存した予測を照合する

Node.js 24、Python 3.12、NumPy 2.3.5、GNU coreutils を使いました。

~~~bash
set -eu
sha256sum --quiet -c SHA256SUMS
npm run build
npm test
npm run pages
node eval/pages.cjs
sha256sum --quiet -c results/v11-frozen.sha256
python -B eval/verify8.py
python -B eval/report11.py
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[build.cjs](build.cjs) は v8 の人物検出器の先頭2,247バイトを再利用し、候補の統合・補正13バイト、v11.0 の追加走査23バイト、v11.1 の追加設定42バイト、マスクの係数496バイトと補正4バイトを連結します。新しい42バイトは拡大走査14バイト、画面端の反射処理15バイト、隣の人や重なった候補の再評価13バイトです。[eval/coverage.cjs](eval/coverage.cjs) ではこの42バイトを除くと旧版と完全に一致することも検査します。学習済み係数は固定です。[v8 の学習手順](REPLAY.md) も参照してください。

### 写真の採点条件

v8 から繰り返し使用している COCO の選定写真500枚（`val8` 200枚、`check8` 300枚）を採点します。比較用の YOLO11n-seg の予測は `val8` のみです。

- [eval/report11.py](eval/report11.py) は従来の立位条件で各検出を正解枠に対応付け直し、保存した画素数からマスクIoUを再計算します。[立位の集計](results/v11-summary.csv) と [v8 との差](results/v11-intervals.csv) を更新します。
- [eval/pose11.py](eval/pose11.py) は群衆扱いを除く高さ32画素以上の全1,992人を正解として採点します。[正解枠](results/pose11-boxes.json) は `[x, y, 幅, 高さ, 属性ビット]` で、ビット0から順に小さい人、近距離相当、座位候補、従来の立位条件を表します。[集計](results/pose11-summary.csv) の `val8+check8` は人物写真500枚、`all` は人物の注釈がない `bgtest8` 150枚も加えた650枚です。
- [eval/paired11.py](eval/paired11.py) は人物写真500枚について、版ごとに検出できた人の違いを数えます。区分ごとに写真単位で復元抽出して5,000回比較し、[F1と各属性の再現率の差](results/pose11-intervals.csv) の2.5・97.5パーセンタイルを求めます。

### 隣り合う人、画面端、遮蔽の集計

[eval/groups11.py](eval/groups11.py) は [正解枠の番号を記録したラベル](results/groups11-labels.json) と保存済みの予測を使います。`--check` で [集計表](results/groups11-summary.csv) と照合し、引数なしで表を再作成します。ラベルは検出結果を使わずに決めます。番号は写真内の正解枠の並び順で、0から始まります。

| 群 | 正解注釈から選ぶ条件 |
|---|---|
| `adjacent` | 2枠のうち高い方の高さを H として、低い方が 0.38H 以上、左右の中心の間隔が 0.12H〜0.65H、下端の高さの差が 0.23H 以下 |
| `wrists` | 上の組のうち、両者が相手側に出した可視の手首の距離が2枠の平均高さの16%以下で、手首の中点が両枠の中心の間にある組 |
| `edge` | 正解枠のいずれかの辺が画面端から1画素以内 |
| `occluded` | COCO の関節点で、位置の注釈があるが見えない点（`v=1`）が3点以上 |
| `overlap` | 同じ写真の別の正解枠との IoU が0.10以上 |

手首は、見えている肩の平均位置を基準に、相手側へ自分の枠の高さの1.5%以上離れたものを使います。肩より上や枠の下部18%にある手首は除きます。該当するのは11枚12組です。握手や物を渡す場面なども入り得るため、実際に手をつないでいるかは判定できません。

写真ごとに検出枠をスコア順に処理し、未対応の正解枠のうち IoU が最大で0.50以上のものを1つ割り当てます。全員の対応を決めてから群別に数えるので、同じ検出で2人を正解にはできません。`both` は2人とも検出した組、`one` は片方だけ検出した組、`neither` はどちらも検出できなかった組の数です。`persons` と `detected` では同じ人が複数の組に入っても群内で1回だけ数えます。各群には重複があります。

## COCO の写真から推論をやり直す

作業領域に各画像と注釈を取得します。外部の配布元にアクセスできる環境、Pillow 13、OpenCV 5.1、sharp 0.35.6 が必要です。[画像の出典と利用条件](corpus/SOURCES.md) も確認してください。作業領域は空のディレクトリを使います。

~~~bash
npm install --no-package-lock
export PEOPLE_ROOT=/tmp/tv11/images TEACH=/tmp/tv11/teach RGBA=/tmp/tv11/rgba
mkdir -p "$PEOPLE_ROOT" "$TEACH"
curl -fL --retry 3 https://huggingface.co/datasets/merve/coco/resolve/main/annotations/person_keypoints_train2017.json -o "$PEOPLE_ROOT/person.json"
python -B corpus/replay11.py
python -B corpus/val8.py
python -B eval/check.py
python -B corpus/pose11.py --split val8 check8 bgtest8
python -B eval/pose11.py --extract "$PEOPLE_ROOT/pose11"
python -B eval/groups11.py --extract "$PEOPLE_ROOT/pose11"
for tag in v11plus v11wide v11 v11fast; do
  node eval/run.cjs "$tag" val8
  node eval/run.cjs "$tag" check8
  node eval/empty.cjs "$tag"
done
python -B eval/report11.py
python -B eval/pose11.py
python -B eval/groups11.py
python -B eval/paired11.py
~~~

`replay11.py` は v8 で固定した画像台帳を読み、画像のハッシュと注釈の件数を検査します。新しいサンプルは抽出しません。調整用データも復元する場合は `python -B corpus/replay11.py --dev` と `python -B corpus/pose11.py --split dev11` を追加します。人物写真449枚と、取得できた背景写真168枚を使用しました。背景用180枚のうち取得できなかった12枚は除いています。画像IDとJPEGのハッシュで評価用の写真との重複を検査します。

## 時間計測と YOLO11n-seg

~~~bash
node bench/rgba.cjs
node bench/fullscreen.cjs v8 v11 v11wide v11plus v11fast
~~~

先頭画像を各3回予備実行し、val8の先頭30枚を順に計測します。出力の枠と全画面マスクの交差・和の画素数を保存済みの結果と照合し、各回のミリ秒を `results/*-full-v11.json` に記録します。画像の復号とファイルの入出力は時間に含みません。

YOLO11n-seg の検出とマスク画素数には [保存済みの200枚分](results/yolo11-val8.json) を使用しました。ONNXで再実行する場合は [使用したモデルと前処理](bench/YOLO11.md) のSHA-256を確認し、同じRGBAファイルを指定します。

~~~bash
python -B bench/yolo11.py --model /path/to/yolo11n-seg.onnx --eval-dir "$TEACH/eval" --rgba-dir "$RGBA" --output /tmp/tv11/yolo11-val8.json
~~~

## 同じ人の一部を隠すテスト

`node bench/rgba.cjs` の出力を使います。各写真から立位の正解枠で高さ最大の1人を選び、元画像にそれぞれ独立に次の変更を加えます。

1. `crop` は正解枠の上端から高さの70%の位置を四捨五入し、そこを画像の下端とします。正解枠もこの下端で切り詰めます。
2. `bar` は元の正解枠の幅全体にわたり、上から37.5%以上62.5%未満に画素中心がある部分を灰色（RGB 各128）で塗ります。こちらの正解枠は元のままです。

[評価スクリプト](eval/visibility.cjs)は `val8` の先頭64枚で、両版の写真用の初期設定が出力する枠と対象の枠との最大IoUを記録します。しきい値はスコア0.70、IoU 0.50です。動作を切り分けるための人工的な条件で、実際の遮蔽物の分布や誤検出率を評価するものではありません。引数は並列数です。

~~~bash
node eval/visibility.cjs 3 > /tmp/visibility11.json
cmp /tmp/visibility11.json results/visibility11.json
~~~

## 動画の描画と応答時間を測る

`npm run pages` の後、PythonのPlaywrightとChromiumがある環境で実行します。ブラウザーの場所は `--chromium` で指定できます。ローカルの一時HTTPサーバーを使います。

~~~bash
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

渋谷のサンプルを1440×1024のウィンドウで再生し、ウォームアップ後に8秒間記録します。`--controls` はマスク切り替え2回、しきい値の連続変更4回、標準への復帰1回を加えます。

- `changes.hz` は描いた枠の位置や大きさの組が変わった回数を秒換算した値で、座標は小数点以下2桁に丸めます。`whole_pixel_changes.hz` は整数に丸めて同じ計算を行います。どちらも人物を正しく追えた割合は測りません。
- `workers.hz` はワーカーから検出結果が届いた頻度、`video.hz` は映像のフレーム通知の頻度、`raf.max_ms` は画面の更新通知の間隔の最大値です。映像素材は25fpsです。マシンの負荷、ブラウザーの描画方式や画面の更新周期によって結果が変わります。

### v11.0 の計測記録と v11.1 の動作確認

[playback11.csv](results/playback11.csv) は **v11.0 開発時** の各条件3回分です。`baseline` は検出結果が届くたびに描画した時点、`updated` は位置補正と入力解像度の自動調整を導入した時点です。両者で重みは同じです。HTML のハッシュは v11 への改称前の実測時点の値です。測定の一部は他の処理の負荷や動画の読み込み待ちの影響を受けています。

上のコマンドを現行版で実行すると **v11.1** の測定値が JSON で標準出力に出ます。v11.1 では、追跡中の人を1回見失った場合、応答を受けた時点から映像時間で最長0.2秒、推定位置を破線で表示します。[eval/motion.cjs](eval/motion.cjs) を `npm test` または `node eval/motion.cjs` で実行すると、推定枠にマスクや人数を加えないこと、期限切れ・連続した見失い・しきい値変更で消えること、再検出で実線に戻ることを検査できます。推定枠の描画も座標の更新回数に含まれます。写真の検出精度の集計には影響しません。
