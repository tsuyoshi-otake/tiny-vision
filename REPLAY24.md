# tiny-vision 5K v24 の再現手順

v24の公開当時のビルドとハッシュを照合するときは、[コミット 8fc0eef](https://github.com/tsuyoshi-otake/tiny-vision/tree/8fc0eef99db0fa0d9a484a35c07da30a4ff1684a)を使ってください。v24.1は人物検出器を引き継ぎ、動画の追跡処理とHTMLを更新しました。[v24.1の配布物と検証手順](REPLAY24.1.md)を参照してください。

## 配布物と集計を確かめる

Node.js 24.22.3、Python 3.12、NumPy、GNU coreutils を使用しました。リポジトリのルートで実行します。最初の集計には同梱の予測を使用できます。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm install
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v24-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[バイト数とファイル内の位置](README.md#重みと判定設定の内訳)と[デモの容量表](https://tsuyoshi-otake.github.io/tiny-vision/#model-size)は、[共通の定義](model-bytes.cjs)から生成します。配布用の重みファイルには重みと係数4,764 B、判定設定144 B、圧縮ヘッダー8 B、予約領域1 Bが入ります。合計4,917 Bで、上限まで83 Bです。配布ファイルと公開ページのSHA-256を示します。

~~~text
7867359f492308eb8ce33a64d0efab9a3b2057268da0f2eb11c48d825d7329f1  release/vision-5k-v24.bin
ef6f2b0f853d8d7b471081460e8fd8688ed992f468714864e389bbe2eb245ad5  release/tiny-vision-5k-v24.js
1a720dbba45ad3d1e27b5f132c651fc42703dca9439f9749d3bee2e830c76e71  release/tiny-vision-5k-v24.html
b80c00f5e5f3cd29a3004cf633fbea88ca349039958fa4043043ad25d84c3684  public/index.html
~~~

## 重なっている人をもう一度調べる

[v23の見逃しの内訳](REPLAY23.md#開発用写真で見逃した人の内訳)では、開発用の最初の分割で、基本枠と重なるために別人の候補が消えた例が37人ありました。v24では、写真と一時停止中の動画で「追加検出」を使う標準設定のときに、この判定を補います。

1. 追加検出の候補ごとに、最も重なる基本枠を探します。IoUが0.36以上0.55未満の候補が対象です。
2. 枠の位置や高さ、頭と足元のずれなど34項目に加え、追加検出A、B、局所的なA、しきい値未満の基本枠、詳細検出の5系統が候補をどれだけ支持するかを各8項目で調べます。各系統の集計から候補自身を除外します。
3. [ロジスティック回帰](person/overlap24.js)の出力が0.20以上で、元の基本枠とIoUが0.90以上の枠が再確認後も残ることを要求します。別の採用済みの人物にIoUが0.36以上重なる候補は追加しません。追加候補同士も得点順に重複を除きます。

先頭4,832 Bはv23と同じです。末尾の[85 B](person/overlap24.bin)は符号付き8ビット係数74個、32ビット浮動小数点の倍率とバイアス、判定に使う整数20、55、90です。0.36は既存の設定を使います。

~~~sh
cmp -n 4832 release/vision-5k-v23.bin release/vision-5k-v24.bin
tail -c 85 release/vision-5k-v24.bin | cmp - person/overlap24.bin
node eval/overlap24.cjs
~~~

[学習と開発比較の手順](train/overlap24/README.md)に、COCO train2017の人物写真1,350枚と人物注釈のない写真250枚の選び方を記載しました。学習行列の2,807件のうち正例は81件です。照合時は既存の基本検出結果と格子出力を再利用し、追加検出の集計と係数の学習を再実行しました。生成した85 Bは配布物と一致しました。

[開発用617枚での比較](results/scene24.csv)では同じ写真の分割を21通りに変え、平均F1は60.7456%から60.8537%になりました。変化は5枚に集中しています。この開発用データは採用条件の選択にも使っています。固定評価と渋谷の素材はこの85 Bの学習に使っていません。

## 元の写真から再評価する

[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 を使います。予測ファイルを更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v24 val8
node eval/run.cjs v24 check8
node eval/empty.cjs v24
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node eval/visibility.cjs --v24 1 > /tmp/visibility24.json
cmp /tmp/visibility24.json results/visibility24.json
~~~

標準設定の予測は中間候補から作り、全650枚で元画像のSHA-256を調べてから、配布版を元画像に適用した結果と枠の座標、得点、順序まで照合しました。しきい値1.20は標準の予測を得点で絞って集計しました。再生用にはv23、軽量再生、「再確認しない」「遠景・混雑を優先」にはv22の保存結果を使用しています。これらの処理は変更していません。

固定200枚の高さ32画素以上、非群衆の人物794人を対象にします。検出得点の高い順に、残る正解のうちIoUが最大かつ0.50以上の人と1対1で対応させます。未対応の検出が採点対象外の人物とIoU 0.50以上で重なる場合は除外します。各JSONの metrics は旧来の立位中心の指標です。全姿勢は[集計CSV](results/pose11-summary.csv)と[条件別CSV](results/groups11-summary.csv)で比較します。

| データ | 設定 | 正検出 | 誤検出 | 見逃し | F1 |
|---|---|---:|---:|---:|---:|
| 固定200枚 | v23 | 387 | 128 | 407 | 59.13% |
| 固定200枚 | v24 | 388 | 128 | 406 | 59.24% |
| 固定200枚 | [YOLO11n-segの保存結果](bench/YOLO11.md) | 647 | 149 | 147 | 81.38% |
| 追加300枚 | v24 | 550 | 191 | 648 | 56.73% |
| 合計500枚 | v24 | 938 | 319 | 1,054 | 57.74% |

500枚ではv23から正検出が3人、誤検出が1件増えました。固定と追加でそれぞれ同じ画像を両版に対して5,000回復元抽出し、[F1差の95%区間](results/pose11-intervals.csv)を求めると−0.0176〜+0.2850ポイントで、ゼロを含みます。別の背景150枚では誤検出が82件から83件に増えました。

[部分的に隠す試験](results/visibility24.json)はv23と比較します。下側30%を切ったときは64人中40人、中央25%に横帯を置いたときは33人を両版で検出しました。固定200枚で手首が近い6組のうち2人とも検出できたのは両版とも4組です。手つなぎの有無を直接示す注釈はありません。

## 動画の検出と表示

FFmpeg 7.1.5、PythonのPlaywright、Chromium 156を使いました。

~~~sh
node bench/shibuya24.cjs > /tmp/shibuya24.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py
python -B bench/playback.py
python -B bench/playback.py --controls
python -B bench/seek.py
~~~

[渋谷の21フレーム](results/shibuya24.json)を512×288画素で処理し、追跡前の枠と直接付けた注釈を比較します。両版とも延べ478人中158人を検出し、誤検出は4件でした。渋谷の写真、動画フレームと反転データは[学習・開発用](REPLAY13.md#渋谷の実写から教師データを作る)に分けています。

[再生記録](results/playback24.json)の24a、24b、24cは通常再生、24controlsはしきい値を操作した各8秒間です。枠の更新回数は補間を含む描画回数、人物検出の回数はWorkerから受け取った結果の数です。時間とコマ落ちは端末や実行時の負荷によって変化します。[場面切り替えの記録](results/seek24.json)には32.05秒への移動、ループ、未読区間への移動、先頭からの再生が含まれます。Safariの実機では未検証です。
