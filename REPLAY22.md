# tiny-vision 5K v22 の再現手順

## 保存した検出結果から再計算する

Node.js 24.22.3、Python 3.12、NumPy、GNU coreutils を使いました。リポジトリのルートで実行します。集計には保存済みの予測を使います。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v22-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v22.bin)は4,827 Bです。[配布ファイル内の位置とバイト数](README.md#重みと判定設定の内訳)は、デモとREADMEの両方で同じ定義から生成しています。配布ファイルのSHA-256を示します。

~~~text
36187d6a487037760c1cfefe2638c539f01e6bd015af5b98a7ac4211d7f240f3  release/tiny-vision-5k-v22.js
8d4270791507ab9a54015dce5938e0608623734d3b24edc918543effd92de190  release/vision-5k-v22.bin
e5ef8d7258974ec8e2625bbf5b27c504693a287d1c9db647ad6077656b4a99d1  release/tiny-vision-5k-v22.html
~~~

COCO val2017の固定200枚で、高さ32画素以上の非群衆人物を対象にIoU 0.50以上で1対1に対応させました。標準設定は正検出386人、誤検出132件、見逃し408人で、F1は58.84%です。同条件のYOLO11n-segの81.38%まで22.54ポイントの差があります。「遠景・混雑を優先」では393人、154件、401人でF1は58.61%です。標準のほうが誤検出は少なく、これを初期設定にしています。

## 開発用の写真で学習する

[v21の圧縮形式](REPLAY21.md)と再確認の設定を引き継ぎました。4,724 Bの後ろに標準でも使う設定1 Bと、任意で使う再判定器102 Bを追加しました。以下の実験は同じ開発用617枚を使っています。固定200枚、追加の300枚、背景150枚は学習から除外しています。渋谷の実写と反転素材を使った[学習実験](REPLAY13.md#渋谷の実写から教師データを作る)も別に管理しています。

### 基本検出が0件の写真で通常候補を再採点

[既存の開発用学習手順](REPLAY20.md#開発用の学習と再現)の `node "$F/gen20.cjs"` まで用意し、同じ環境でリポジトリのルートから実行します。

~~~sh
set -eu
export TV_ROOT="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$WORK"
D="$TV_ROOT/train/empty22"
node "$D/gen22.cjs"
python -B "$D/empty22.py" --repeat > empty22-repeated.csv
cmp empty22-repeated.csv "$TV_ROOT/results/empty22-repeated.csv"
~~~

`--repeat` を外すと元の5分割だけを再現します。全21回で追加候補の3つの判定器、枠の補正、再確認は分割ごとに他の4分割から学び直します。表の0〜40は既存の詳細分類器の採用基準を緩める量を100倍した値です。既存のv21標準にはこの再採点がありません。40を選ぶ際にも同じ開発用写真を使っています。各回は独立した評価ではありません。

通常の候補の位置と特徴を使います。基本検出0件のときに拡大・回転走査を追加する処理はありません。追加枝の確定枠とIoUが0.36以上の候補を除き、残りは高得点順に同じ条件で重複を除きます。元の低得点枠と重複する場合は再採点後の枠を残します。表示しきい値はすべての判定の後に適用します。

開発用617枚中、基本検出が0件なのは151枚です。人物写真32枚に149人、背景写真119枚を含みます。初回の5分割では、151枚に対するv21標準の9正検出と5誤検出に、正検出7人と誤検出6枠が加わりました。追加の正検出のうち4人は同じ写真に写っています。画面端の正検出が3人、遮蔽のある正検出が2人増えました。高さ75画素未満の正検出数は変わりませんでした。

[5分割を21回繰り返した結果](results/empty22-repeated.csv)

### 詳細検出の候補を再判定する102 B

[再判定器](person/peers22.js)は詳細検出で残った候補と追加格子A・B、Aの局所候補、遠景の候補を照合します。人物枠の重なり、位置、点数など84個の特徴を使います。モデルの位置4725〜4826に符号付き8ビットの係数84 B、倍率とバイアス各4 B、設定10 Bを保存します。リポジトリのルートから `node eval/peers22.cjs` を実行すると、写真を使わずに係数と判定条件を検査できます。

再学習には[v20の手順](REPLAY20.md#開発用の学習と再現)で `node "$F/gen20.cjs"` まで進めた環境と作業ディレクトリを使います。リポジトリのルートから実行します。

~~~sh
set -eu
export TV_ROOT="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$WORK"
node "$TV_ROOT/train/peers22/gen22.cjs"
python -B "$TV_ROOT/train/peers22/fit22.py" --output peers22.bin --splits 6 > peers22.csv
cmp peers22.bin "$TV_ROOT/person/peers22.bin"
~~~

開発用617枚でv13の基本検出が見逃した人にIoU 0.50以上で重なる候補を正例にします。2,738候補のうち無視対象7件を除き、2,731件（正例258件）で配布用の係数を学習します。CSVは同じ写真を6通りに5分割し、各回とも対象写真を学習から外して再判定の効果を調べた結果です。v21標準を基準に、高さ75画素未満の採用基準だけを0.40緩める場合、再判定器だけを用いる場合、両方を組み合わせる場合を比較します。この比較にはv22のほかの変更を含めていません。

[5分割を6回繰り返した結果](results/peers22.csv)

## 写真と動画の再評価
[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v22 val8
node eval/run.cjs v22 check8
node eval/empty.cjs v22
node eval/run.cjs v22support val8
node eval/run.cjs v22support check8
node eval/empty.cjs v22support
node eval/run.cjs v22off val8
node eval/run.cjs v22off check8
node eval/empty.cjs v22off
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node bench/rgba.cjs
node bench/fullscreen.cjs --boxes v22
node eval/visibility.cjs --v22 4 > /tmp/visibility22.json
cmp /tmp/visibility22.json results/visibility22.json
node eval/visibility.cjs --v22support 3 > /tmp/visibility22support.json
cmp /tmp/visibility22support.json results/visibility22support.json
~~~

配布用の予測を作る際は650枚の写真を再度読み込み、v22の画像走査を3設定で共有し、判定の分岐で各設定の結果を取り出しました。元の写真のハッシュを照合し、各設定の全枠の座標、スコア、順序を事前に保存した候補からの再計算と照合しました。各区分の1枚目と102枚目は3設定とも配布版のAPIを個別に呼んでも一致しました。上記のコマンドでは設定ごとに最初から実行します。各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の検出F1には[集計CSV](results/pose11-summary.csv)を使います。

[固定200枚と追加300枚の比較](README.md#yolo11n-segとの比較)には[保存済みのYOLO11n-segの予測](results/yolo11-val8.json)と同じ採点基準を使いました。500枚での差の区間推定では各区分の中で写真単位に復元抽出を5,000回行いました。版の比較に同じ評価画像を繰り返し使っており、区間推定には設定選択の影響を含みません。

### 動画の再生と検出

FFmpeg 7.1.5、PythonのPlaywright、Chromium 156（/usr/bin/chromium）を使用しました。比較用に[v21.1](https://github.com/tsuyoshi-otake/tiny-vision/tree/085ae7572c4ad8ac982d4e31be8357726f13477e)のリポジトリで `npm run pages` を実行し、生成された public フォルダーの絶対パスを BEFORE に指定します。

~~~sh
node bench/shibuya22.cjs > /tmp/shibuya22.json
npm run pages
python -B bench/playback.py --directory "$BEFORE"
python -B bench/playback.py
python -B bench/playback.py
python -B bench/playback.py --directory "$BEFORE"
python -B bench/playback.py --controls
python -B bench/playback.py
python -B bench/playback.py --directory "$BEFORE"
python -B bench/playback.py --directory "$BEFORE"
python -B bench/playback.py
python -B bench/seek.py
~~~

[渋谷の21フレーム](results/shibuya22.json)では再生用の高速設定を使い、追跡前の枠を直接の注釈と照合しました。[ブラウザーの記録](results/playback22.json)は上記の順に21a、22a、22b、21b、22c、22d、21c、21d、22eです。各8秒間の測定で5回目の22cはしきい値を操作しています。枠の描画更新には補間が入ります。検出回数はWorkerから結果を受け取った回数です。時間とコマ落ちは環境や負荷で変わります。

[場面切り替え試験](results/seek22.json)では、停止中に「別方向」を押して32.05秒に移動し、縮小したフレームの画素差が31.92秒よりも32.24秒に近いことを確認しました。終端からのループ、読み込んでいない区間への移動、先頭からの再生も試し、初期化データと先頭の動画片の取得が各1回で済むことを確認しました。Safariの実機は未検証です。
