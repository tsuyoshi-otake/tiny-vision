# tiny-vision 3K v11 の検証手順

リポジトリのルートから実行します。配布物の再構築と採点の検算には画像もネットワークも不要です。画像を使う再実行や時間計測は同名の結果ファイルを更新するので、配布状態の検査を最初に行います。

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
python -B eval/paired11.py
~~~

- [build.cjs](build.cjs) は v8 の人物検出器のうち先頭2,247バイトを再利用し、候補の統合・補正13バイト、追加走査23バイト、マスクの係数496バイトと補正4バイトを連結します。学習済み係数は固定です。v8 の学習を再現する場合は [v8 の手順](REPLAY.md) を参照してください。
- [eval/report11.py](eval/report11.py) は立位条件の正解枠に検出を対応付け直し、保存した画素数からマスクIoUを再計算します。[eval/pose11.py](eval/pose11.py) は同じ検出を別の正解集合で採点し、旧条件で除外された人も評価します。正解枠は `[x, y, 幅, 高さ, 属性ビット]` で、ビット0から順に小さい人、近距離相当、座位相当、従来の立位条件を表します。
- [eval/paired11.py](eval/paired11.py) は500枚の同一人物について、一方だけで検出した人数を数えます。写真を区分ごとに復元抽出して5,000回比較し、差の2.5・97.5パーセンタイルを求めます。写真内の複数人をまとめて再抽出します。
- 記録名は `v11wide` が写真の初期設定、`v11` が追加走査を切った設定、`v11fast` が再生中の設定です。通常のスコア下限は0.70です。`v11wide1.2` は同じ写真用の検出からスコアが1.20未満の枠を除いて採点します。拡張のオン・オフで同じバイナリを使います。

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
for tag in v11wide v11 v11fast; do
  node eval/run.cjs "$tag" val8
  node eval/run.cjs "$tag" check8
  node eval/empty.cjs "$tag"
done
python -B eval/report11.py
python -B eval/pose11.py
python -B eval/paired11.py
~~~

`replay11.py` は v8 で固定した画像台帳を読み、画像のハッシュと注釈の件数を検査します。新しいサンプルは抽出しません。調整用データも復元する場合は `python -B corpus/replay11.py --dev` と `python -B corpus/pose11.py --split dev11` を追加します。人物写真449枚と、取得できた背景写真168枚を使用しました。背景用180枚のうち取得できなかった12枚は除いています。画像IDとJPEGのハッシュで評価用の写真との重複を検査します。

## 時間計測と YOLO11n-seg

~~~bash
node bench/rgba.cjs
node bench/fullscreen.cjs v8 v11 v11wide v11fast
~~~

先頭画像を各3回予備実行し、val8の先頭30枚を順に計測します。出力の枠と全画面マスクの交差・和の画素数を保存済みの結果と照合し、各回のミリ秒を `results/*-full-v11.json` に記録します。画像の復号とファイルの入出力は時間に含みません。

YOLO11n-seg の検出とマスク画素数には [保存済みの200枚分](results/yolo11-val8.json) を使用しました。ONNXで再実行する場合は [使用したモデルと前処理](bench/YOLO11.md) のSHA-256を確認し、同じRGBAファイルを指定します。

~~~bash
python -B bench/yolo11.py --model /path/to/yolo11n-seg.onnx --eval-dir "$TEACH/eval" --rgba-dir "$RGBA" --output /tmp/tv11/yolo11-val8.json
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

[各回の記録](results/playback11.csv) の `baseline` はv11の開発中に同じ重みを使い、検出結果が届くたびに枠を描画した時点、`updated` は位置補正と入力解像度の自動調整を含む現行版です。HTMLのハッシュはv11への改称前の実測時点の値です。モデルのバイト列と動画処理は同一です。配布するデモは現行版のみとしました。測定の一部は他の処理の負荷や動画の読み込み待ちの影響を受けています。表の値は単一の処理変更だけに起因する差とは限りません。
