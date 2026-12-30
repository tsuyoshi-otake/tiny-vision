# tiny-vision 5K v17 の再現手順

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
sha256sum --quiet -c results/v17-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v17.bin)は4,951 Bです。評価開始前に次の2ファイルを確定しました。

~~~text
226250ece40a02c6a1a7c808b191542491283a3c89d08eeec0ab818b13764a0c  release/tiny-vision-5k-v17.js
e4b94598eeb920aef44bd95485c37447c25b126b4cb084de5550c0a1cec3f954  release/vision-5k-v17.bin
~~~

### 学習した係数と設定

先頭4,892 Bは[v16](REPLAY16.md)と同じです。[内訳表](README.md#重みと判定設定の内訳)の最後に3項目を追加しました。写真と停止中の映像の追加検出で使います。

- [枠の補正](person/vote17.js)に1 B。基本検出の各枠について、重なりが最大の候補をA・Bから1件ずつ選びます。IoUが0.36以上なら幅と高さの比の対数を求め、該当がない枝は変化量を0とします。2枝の平均に13/128を掛けて指数を取り、幅と高さに掛けます。中心を維持し、画像からはみ出た部分は切ります。スコアと追加検出の判定には影響しません。
- [遠景の探索設定](person/scale.js)に4 B。基本検出で2人以上見つかったときに、追加検出と共通の細かい4段階の格子で基本検出器を動かします。格子幅は3.2画素から1.27倍刻みです。Aと第3層までの計算を共有します。採点の際は0.44を加え、他の人物との足元の並びに応じて最大0.65を加えます。
- [遠景の再判定](person/far17.bin)に54 B。周辺の人物との位置関係や外観など45項目に、頭部スコアから0.8を引いて0〜2に収めた1項目を加えます。8ビット整数46個と32ビット浮動小数点の倍率・バイアス各1個です。A・Bと同じく基本検出にIoU 0.36以上で重なる候補は除外し、残りのうち合計点が0以上の枠をA・Bとまとめて重複除去します。

## 開発用の写真だけで学習する

[v15の学習手順](train/focus15/NOTES.md)に続いて、同じ作業ディレクトリで実行します。S、F、WORK、PEOPLE_ROOT は同手順で指定した絶対パスです。基本検出の予測は d15atss6.json から再利用します。学習にはSciPyとPyTorchも使います。

~~~sh
set -eu
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
THREADS=2 python -B "$S/raw.py" dev
node "$F/gen17.cjs"
python -B "$F/vote17.py" --output vote17.bin --fine far17.bin
cmp vote17.bin "$F/../../person/vote17.bin"
cmp far17.bin "$F/../../person/far17.bin"
~~~

[データ作成](train/focus15/gen17.cjs)は細かい格子の上位60件を縮尺ごとに集め、各写真で最大15件の候補を作ります。中間ファイル fine17.f64 は64ビット浮動小数点で保存します。[遠景の判定器](train/focus15/fine17.py)はL2正則化付きロジスティック回帰です。学習時には基本検出と重なる候補も使い、その場合だけ1になる変数を追加します。この係数は実行時には不要です。[枠の補正](train/focus15/vote17.py)では元の枠と最も近い正解とのIoUが0.25以上の例を使いました。補正後のIoUが0.50を超えたかを滑らかな関数で近似し、過大な変形に罰則を付け、0〜64の整数から係数を選びます。

COCO train2017の開発用617枚には人物注釈のない168枚が含まれます。写真の順番を5で割った余りで分割し、A・Bの再判定器と今回の係数だけを残り4組で学習し直しました。結果は1,819人に対する開発時の比較です。ほかの既存処理の一部にもこの開発用写真を使用しており、複数案から選んだ後の数値です。

| 条件 | 正検出 | 誤検出 | 見逃し | F1 |
|---|---:|---:|---:|---:|
| v16 | 941 | 381 | 878 | 59.9172% |
| 枠の補正だけ | 944 | 378 | 875 | 60.1082% |
| 遠景の追加だけ | 947 | 387 | 872 | 60.0698% |
| 両方 | 950 | 384 | 869 | 60.2601% |

補正係数は分割ごとに13、10、11、13、11、開発用全体では13でした。両方の変更で新たに検出した10人のうち6人は同じ分割に集中し、1人を取りこぼしました。別途、学習用2,233枚の候補66,985件で、枠の大きさをそろえて畳み込みの中間出力から再判定する方法も試しました。開発用写真では正検出が減ったため配布モデルには含めていません。

## 写真と動画の再評価
[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v17 val8
node eval/run.cjs v17 check8
node eval/empty.cjs v17
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node bench/rgba.cjs
node bench/fullscreen.cjs --boxes v17
node eval/visibility.cjs --v17 3 > /tmp/visibility17.json
cmp /tmp/visibility17.json results/visibility17.json
~~~

配布用の予測を作る際は、変更のないv13の基本検出を再利用し、追加検出は元の写真650枚からやり直しました。固定200枚の先頭30枚と各区分の先頭画像では、配布モデルを最初から実行し、座標とスコアを照合しました。各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の検出F1には[集計CSV](results/pose11-summary.csv)を使います。

固定200枚では正検出が同数、誤検出が3件増えました。別の300枚で正検出が9人増え、誤検出が2件減りました。固定200枚を含む500枚の結果と各区分の結果を両方[比較表](README.md#yolo11n-segとの比較)に載せています。比較対象は[保存済みのYOLO11n-segの予測](results/yolo11-val8.json)です。

~~~sh
node bench/shibuya17.cjs > /tmp/shibuya17.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

[渋谷の21フレーム](results/shibuya17.json)はFFmpeg 7.1.5で切り出しました。[ブラウザーでの再生](results/playback17.json)ではChromiumで8秒ずつ、v16、v17、v17、v16の順に測りました。最後の17cではしきい値を連続で操作します。旧版は[v16のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/fd7448ec81efd5ad01b48e8244f231028467c08f)で生成した public フォルダーを --directory で指定します。時間やコマ落ちは測定時の負荷で変わります。

[畳み込み後の活性化](person/network.js)では、独立した4個の値をまとめて計算します。1個でも近似の範囲外または丸めが不確実なら、4個とも個別に従来の方法で計算します。[活性化の検算](eval/activation.cjs)と[格子の共有・枠の補正のテスト](eval/refine17.cjs)は npm test に含まれます。
