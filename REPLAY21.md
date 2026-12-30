# tiny-vision 5K v21 の再現手順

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
sha256sum --quiet -c results/v21-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v21.bin)は4,724 Bです。次の2ファイルで検出と再確認の各設定を検証しました。

~~~text
db81bf627deb319771110a69823009b3d04e922a85b9893a98f71ecc33d0fad3  release/tiny-vision-5k-v21.js
ac10aab589f478f547c0985890882426f70a3145f715f2f4c5bc3b9db05f3afa  release/vision-5k-v21.bin
~~~

## 圧縮とバイト数の検査

1. [ビルド](build.cjs)でv20の4,977 Bを組み立てます。[圧縮処理](pack21.cjs)は畳み込み係数の記号列、倍率、バイアス、採点器、設定を1本の適応型rANS符号列にまとめます。記号の頻度は一様な初期値から更新します。追加検出の重みは先行する検出器との差分を使います。
2. [復号処理](person/compact21.js)は最初の4 Bから状態を読み、続く4 BをCRC-32として扱います。位置8〜4716の4,709 Bから、旧形式の圧縮ヘッダーを含む4,973 Bを復元してチェックします。CRC-32で検出するのは偶発的な破損です。
3. 末尾の7 Bは圧縮せずCRC-32の範囲からも外します。元の再確認用の4 Bと新しい設定3 Bです。配布ファイルの先頭4,721 Bからv20の4,977 Bが完全に復元できることを[テスト](eval/compact21.cjs)で検算します。
4. [容量の検査](eval/bytes.cjs)は、復号中に各項目で実際に消費したバイト数と[一覧](model-bytes.cjs)を照合し、単体HTMLとREADMEの表も検査します。圧縮前の追加検出AとBのヘッダーは保存容量が0 Bとなり、表は42行から40行になりました。

## 再確認の条件

[判定](person/filter20.js)は写真と一時停止時の追加検出に適用します。動画再生中の高速経路と追跡は変更していません。検出後の表示しきい値は全設定で既定値0.70です。

| 位置 | 値 | 判定での使い方 |
|---|---:|---|
| 4717 | 60 | 画像の高さの60%以上を占める基本枠は残す |
| 4718 | 20 | 標準の採用基準は再確認用の分類器の出力0.20 |
| 4719 | 2 | 画像端との余白が枠の幅または高さの2%未満なら残す |
| 4720 | 170 | 基本検出のスコアが1.70以上なら残す |
| 4721 | 75 | 「小さい枠を残す」では高さ75画素未満の基本枠を残す |
| 4722 | 100 | 同設定では追加候補の平均点が−1.00以上なら残す |
| 4723 | 30 | 同設定の残りの枠は再確認用の分類器の出力0.30以上で採用する |

「小さい枠を残す」では、頭と肩のスコアが0.80以上の基本枠も残します。0.80は追加検出で使う設定を共用します。平均点には追加検出Bと追加検出Aの局所候補を使います。各系統で基本枠とのIoUが最大の枠を選び、IoUと再採点前のスコアを掛けた値の平均を取ります。重なりがない系統の寄与は0です。頭が見えないこと自体による減点はありません。「再確認しない」ではv19と同じ枠を返します。

## 開発用617枚で再確認の条件を比較する

リポジトリのルートで次を実行すると、Python 3.10以降の標準ライブラリだけで[分割ごとの84行](results/guard21-repeated.csv)の件数と指標の整合性を調べ、再集計した16行を[保存済みの集計表](results/guard21-summary.csv)と照合できます。写真の読み込みや再学習は行いません。

~~~sh
python -B train/guard21/aggregate.py --check
~~~

全分割を再現するには、[v20の学習手順](REPLAY20.md#開発用の学習と再現)で `node "$F/gen20.cjs"` まで進めます。その環境と作業ディレクトリを使い、リポジトリのルートから実行します。

~~~sh
set -eu
ROOT="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$WORK"
python -B "$ROOT/train/guard21/guard21.py" > guard21-repeated.csv
python -B "$ROOT/train/guard21/aggregate.py" < guard21-repeated.csv > guard21-summary.csv
cmp guard21-repeated.csv "$ROOT/results/guard21-repeated.csv"
cmp guard21-summary.csv "$ROOT/results/guard21-summary.csv"
~~~

COCO train2017の開発用617枚、正解1,819人を写真単位で5分割します。基本検出と特徴量を固定し、追加候補の3つの判定器、枠の補正係数、基本検出の再確認用の判定器を残りの4分割で学習します。元の写真順での1回（original）に、乱数シード20で並べ替えた10回を加えて条件を検討しました（initial）。シード21でさらに10回（additional）確認しました。全21回（all）は同じ写真を使っており、独立した評価ではありません。

mean30とmean35は、v20で再確認の対象となる基本枠のうち、高さ75画素以上、頭部のスコアが0.8未満、追加候補2系統の位置の一致度を加味したスコアの平均が−1未満の枠だけを判定します。再確認で人物である確率がそれぞれ0.30未満、0.35未満となった枠を除外します。集計表は分割ごとの値の平均を示します。各属性の列は正検出人数、adjacentとwristsは両者を検出できた組数です。F1_delta_vs_v20はF1の差（ポイント）、F1_wins_vs_v20はF1が上回った回数、max_loss_vs_v19で始まる列はv19からの減少が最も大きかった回の減少数です。

開発用617枚での平均F1は、再確認なし59.8762%、標準59.9686%、mean30で60.0766%、mean35で60.1422%でした。mean35では遮蔽された正解を失う分割があったため、再確認なしと比べて全分割で小さい人と遮蔽された人の正検出数を維持できたmean30を「小さい枠を残す」に採用しました。渋谷のデモ素材や左右反転画像はこの開発用データとCOCOの評価用データに含めていません。

## 評価での変化

| 区分 | 設定 | 正検出 | 誤検出 | 見逃し | 検出F1 |
|---|---|---:|---:|---:|---:|
| 固定200枚 | 標準 | 385 | 132 | 409 | 58.73% |
| 固定200枚 | 小さい枠を残す | 386 | 138 | 408 | 58.57% |
| 追加300枚 | 標準 | 537 | 186 | 661 | 55.91% |
| 追加300枚 | 小さい枠を残す | 540 | 184 | 658 | 56.19% |
| 合計500枚 | 標準 | 922 | 318 | 1,070 | 57.05% |
| 合計500枚 | 小さい枠を残す | 926 | 322 | 1,066 | 57.16% |

500枚では小さい人の正検出が5人増え、座位候補は1人減りました。画面端と遮蔽はそれぞれ1人増えました。隣り合う人を両方検出したのはどちらも195/607組、手首が近い組では8/12組です。区分は互いに重なります。500枚での[検出F1差の95%区間](results/pose11-intervals.csv)は−0.20〜+0.45ポイントで、固定200枚では誤検出が増えてF1が下がりました。評価を確認してから従来の判定を標準に残し、新しい設定を選択式にしました。これらの写真は開発用の学習から分離していますが、版ごとの比較に繰り返し使っています。

## 写真と動画の再評価
[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v21 val8
node eval/run.cjs v21 check8
node eval/empty.cjs v21
node eval/run.cjs v21support val8
node eval/run.cjs v21support check8
node eval/empty.cjs v21support
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node bench/rgba.cjs
node bench/fullscreen.cjs --boxes v21
node eval/visibility.cjs --v21 4 > /tmp/visibility21.json
cmp /tmp/visibility21.json results/visibility21.json
node eval/visibility.cjs --v21support 3 > /tmp/visibility21support.json
cmp /tmp/visibility21support.json results/visibility21support.json
~~~

配布用の予測を作る際は、変更のないv13の基本検出を再利用し、追加検出は元の写真650枚からやり直しました。標準設定の全650枚でv20の検出枠の座標、スコア、順序と一致することを確認しました。各区分の先頭画像では3設定とも配布モデルを最初から実行し、座標とスコアを照合しました。固定200枚の先頭30枚は標準設定でもう一度最初から実行しました。各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の検出F1には[集計CSV](results/pose11-summary.csv)を使います。

[固定200枚と追加300枚の比較](README.md#yolo11n-segとの比較)に、[保存済みのYOLO11n-segの予測](results/yolo11-val8.json)と同じ採点基準を使いました。500枚の差の区間推定では、各区分の中で写真単位に復元抽出を5,000回行いました。

~~~sh
node bench/shibuya21.cjs > /tmp/shibuya21.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

[渋谷の21フレーム](results/shibuya21.json)はFFmpeg 7.1.5で切り出しました。[ブラウザーでの再生](results/playback21.json)ではChromiumで8秒ずつ、v20、v21、v21、v20の順に測りました。最後の21cではしきい値を連続で操作します。旧版は[v20のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/a157802af9801b19d4da9c15df7049b528ebe19a)で生成した public フォルダーを --directory で指定します。時間やコマ落ちは測定時の負荷で変わります。
