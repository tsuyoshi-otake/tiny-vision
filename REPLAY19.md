# tiny-vision 5K v19 の再現手順

## 保存した検出結果から再計算する

Node.js 24.22.3、Python 3.12、NumPy、GNU coreutils を使いました。リポジトリのルートで実行します。この検算には写真の再取得も学習も不要です。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v19-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v19.bin)は4,849 Bです。評価開始前に次の2ファイルを確定しました。

~~~text
78ab8814921a904d8fa740e9e06c7ca7fad6ce881253e776e8b9f86cd89d9d62  release/tiny-vision-5k-v19.js
1a294d3c9fa47cd64d7802492ac9bae3e9861ca3ab1619bcdbfb0e441718c459  release/vision-5k-v19.bin
~~~

## 追加した4バイト

[v18のバイナリ](release/vision-5k-v18.bin)の末尾に、次の4個の符号なし8ビット整数を付けました。学習済みの係数は共通です。[全39項目](README.md#重みと判定設定の内訳)には圧縮ヘッダーと予約領域も含みます。

| 先頭を0とする位置 | 保存値 | 使い方 |
|---:|---:|---|
| 4845 | 3 | 基本検出のスコアが0.70以上の人が3人以上のときにBの候補数を増やす |
| 4846 | 32 | そのときのBの候補上限。通常は15件 |
| 4847 | 47 | Aの追加処理で最も得点が高い枠とIoUが0.47以上の候補を除く |
| 4848 | 40 | Aの追加処理で再判定スコアから0.40を引く |

[追加検出](person/scale.js)は写真と停止中の映像で使います。Aでは近くの枠の位置と大きさを平均すると、隣り合う人の境界が失われることがあります。通常の処理後に同じ格子の最高得点の位置で候補を作り直します。既に採用した枠とのIoUが0.36以上なら追加しません。頭部の加点はv18と同じで、頭が隠れたことによる減点はありません。[テスト](eval/twins19.cjs)で係数の一致と追加した設定の境界を確認します。

## 開発用の比較を再現する

[v17の学習手順](REPLAY17.md#開発用の写真だけで学習する)に続けて、同じ環境と作業ディレクトリで実行します。v15で生成したAとBの候補、v17の遠景の候補を使います。

~~~sh
set -eu
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
node "$F/gen19.cjs"
python -B "$F/peaks19.py" > peaks19.csv
cmp peaks19.csv "$F/../../results/peaks19.csv"
~~~

[候補生成](train/focus15/gen19.cjs)と[採点](train/focus15/peaks19.py)にはCOCO train2017の開発用617枚を使いました。対象は1,819人で、人物注釈のない168枚を含みます。写真単位の5分割で、A・Bと遠景の再判定にはそれぞれ残り4分割から学習した係数を使いました。枠の補正係数はv17で各分割に選んだ値です。条件を選ぶために繰り返し使った開発用の結果です。

| 方式 | 正検出 | 誤検出 | 見逃し | F1 | 小さい人 | 大きい人 | 隣り合う2人 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v18 | 950 | 384 | 869 | 60.2601% | 154 | 228 | 268組 |
| Bの候補を拡大 | 955 | 393 | 864 | 60.3094% | 159 | 228 | 269組 |
| Aの最高得点の枠を追加 | 953 | 386 | 866 | 60.3547% | 154 | 231 | 268組 |
| 併用 | 958 | 395 | 861 | 60.4035% | 159 | 231 | 269組 |

[全項目のCSV](results/peaks19.csv)で bgFP は人物注釈のない写真に出した枠数です。Aだけで増えた3人は同じ分割に集中しました。両方を使う設定を評価前に固定しました。500枚の評価では小さい人の正検出は182人のままで、開発用での改善は再現しませんでした。渋谷の写真・動画とその左右反転は、開発用の比較やCOCO評価から分けています。

## 作業メモリと数値の一致

[パッチの特徴量](person/patchrank.js)の計算では、8ビットのRGBA入力から必要な画素を直接読みます。50×80×3個の画素を複製する48,000 Bの配列を、80行の位置を保存する640 Bの配列に置き換えました。この差は候補1件当たりの一時配列に限られます。小数の入力では従来の32ビット浮動小数点への丸めを保ちます。[v18との照合](eval/patch19.cjs)は画面端や勾配が同じ色チャンネルを含む5入力、3枠を使います。

## 写真と動画の再評価
[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v19 val8
node eval/run.cjs v19 check8
node eval/empty.cjs v19
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node bench/rgba.cjs
node bench/fullscreen.cjs --boxes v19
node eval/visibility.cjs --v19 4 > /tmp/visibility19.json
cmp /tmp/visibility19.json results/visibility19.json
~~~

配布用の予測を作る際は、変更のないv13の基本検出を再利用し、追加検出は元の写真650枚からやり直しました。固定200枚の先頭30枚と各区分の先頭画像では、配布モデルを最初から実行し、座標とスコアを照合しました。各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の検出F1には[集計CSV](results/pose11-summary.csv)を使います。

[固定200枚と追加300枚の比較](README.md#yolo11n-segとの比較)に、[保存済みのYOLO11n-segの予測](results/yolo11-val8.json)と同じ採点基準を使いました。500枚の差の区間推定では、各区分の中で写真単位に復元抽出を5,000回行いました。

~~~sh
node bench/shibuya19.cjs > /tmp/shibuya19.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

[渋谷の21フレーム](results/shibuya19.json)はFFmpeg 7.1.5で切り出しました。[ブラウザーでの再生](results/playback19.json)ではChromiumで8秒ずつ、v18、v19、v19、v18の順に測りました。最後の19cではしきい値を連続で操作します。旧版は[v18のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/038ccab4486554ec7ff695c174d1b2130349d332)で生成した public フォルダーを --directory で指定します。時間やコマ落ちは測定時の負荷で変わります。
