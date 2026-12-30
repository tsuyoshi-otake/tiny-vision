# tiny-vision 5K v16 の再現手順

## 保存済みの予測を検算する

Node.js 24.22.3、Python 3.12、NumPy、GNU coreutils を使用しました。ここまでは画像の再取得が不要です。リポジトリ直下で実行します。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v16-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[配布バイナリ](release/vision-5k-v16.bin) は4,892 Bです。SHA-256 は以下の通りです。

~~~text
2a7024181970f588b3911acc641a77c6b66c863237c0d3c5db55d0177ce5bc21  release/vision-5k-v16.bin
22e3aa7dfc9594425d0f0a71bea8383c61114656a2b75c32702896ecbc1230e8  release/tiny-vision-5k-v16.js
~~~

### 係数を保持した圧縮

[内訳表](README.md#重みと判定設定の内訳)の先頭4,230 Bはv15と同じです。2つの追加検出の再判定器と頭部判定器に[符号化](pack-rank.cjs)と[復号](person/rice.js)を追加しました。8ビット符号付き整数を0、−1、1、−2、2の順に0、1、2、3、4へ写します。32で割った商の数だけ0を並べ、1に続けて余りの5ビットを下位から書きます。端数ビットは0で埋めます。各組の末尾には倍率2個とバイアス1個を元の32ビット浮動小数点で保存します。

| 対象 | v15 | v16の係数 | 倍率とバイアス | v16の合計 |
|---|---:|---:|---:|---:|
| 追加検出Aの再判定 | 165 B | 131 B | 12 B | 143 B |
| 追加検出Bの再判定 | 165 B | 129 B | 12 B | 141 B |
| 頭と肩の採点 | 372 B | 341 B | 12 B | 353 B |
| 合計 | 702 B | 601 B | 36 B | 637 B |

[符号化のテスト](eval/rice.cjs)で全256通りの値を含む列の往復と破損時の処理、[モデルのテスト](eval/region16.cjs)で復元した全係数、倍率、バイアスのv15との一致を確認します。別に判定設定が18 Bから25 Bに増えたため、ファイル全体の削減は58 Bです。メモリには復元した702 Bを保持します。

## 開発用写真で設定を選ぶ

学習済み係数は[v15](REPLAY15.md)と同じです。[v15の学習手順](train/focus15/NOTES.md)を終えた作業ディレクトリで次を実行します。F はリポジトリ内の train/focus15 の絶対パスです。

~~~sh
python -B "$F/diagnose.py" --cap32 > diagnose15.csv
python -B "$F/distance16.py" > distance16.csv
cmp diagnose15.csv "$F/../../results/diagnose15.csv"
cmp distance16.csv "$F/../../results/distance16.csv"
~~~

[候補の段階別集計](results/diagnose15.csv)は開発用617枚、1,819人です。人物注釈のない168枚も誤検出の集計に含めます。v13が見逃した915人について、各段階でIoU 0.50以上の候補がある人数を数えました。

| 段階 | 候補が残る人数 |
|---|---:|
| 2系統の全縮尺で各上位60件 | 766 |
| 各系統の上位350件 | 708 |
| 近くの枠をまとめて各15件まで | 368 |
| 基本検出との重複を除外 | 337 |
| 頭部加点で採用可能な点に到達 | 34 |
| v15の最終追加 | 28 |

採点前の候補と正解に最大数の1対1対応を取ると、基本検出904人と合わせて1,241人まで対応できます。上限を各32件にした場合は1,378人です。この数は正解を見て選んだ場合の上限です。各32件の試験では候補の質の見極めが課題となり、v16は各15件を維持しました。

[加点別の開発用結果](results/distance16.csv)では、写真のインデックスを5で割った余りで分け、各回で2つの再判定器を4組で学習し、残る1組だけを予測しています。既存の基本検出器や頭部判定器は固定しています。係数や設定を選ぶために繰り返し参照した開発用結果です。横幅を56%に縮めた追加学習や、候補を中心に大きさをそろえた切り出しで再採点する案も試しましたが、配布モデルへの採用は見送りました。

### 加点の式

[写真と一時停止中の処理](person/scale.js)で、基本検出のスコアが0.70以上の枠数を N、候補の高さを h、処理画像の高さを H とします。clip は0〜1への制限です。ピクセル数は処理画像の座標系を使います。

- 頭部の応答は「頭部スコア − 0.80」を0〜2に制限します。係数を 0.20 ＋ 0.60 × clip((h/H − 0.50) × 3) とし、応答に掛けます。加点は最大1.60です。頭が隠れていても減点しません。
- 遠景の加点は 0.60 × clip((85 − h) / 40) × clip(ln(1 ＋ N) − 0.65) です。基本検出がない場面や高さ85画素以上では0になります。
- 追加候補の採否とスコアだけを変えます。基本検出の採否、枠の座標の推定、重複除外の基準、動画再生中の検出器はv15と共通です。

## 写真と動画の再評価

[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v16 val8
node eval/run.cjs v16 check8
node eval/empty.cjs v16
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node eval/distance16.cjs 2 > /tmp/ablation16.csv
cmp /tmp/ablation16.csv results/ablation16.csv
node bench/rgba.cjs
node bench/fullscreen.cjs --boxes v16
node eval/visibility.cjs --v16 3 > /tmp/visibility16.json
cmp /tmp/visibility16.json results/visibility16.json
~~~

配布用の予測を作る際は、変更のないv13の基本検出を再利用し、追加検出は元の写真650枚からやり直しました。固定200枚の先頭30枚と各区分の先頭画像では、配布モデルを最初から実行し、座標とスコアを照合しました。各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の検出F1には[集計CSV](results/pose11-summary.csv)を使います。

[加点の比較スクリプト](eval/distance16.cjs)は各JPEGのSHA-256を照合し、追加の2系統を計算し直します。同じ候補を使い、v15相当、近景だけ、遠景だけ、両方の4条件を比較します。v15相当と両方の条件では保存済みのv15・v16の全予測との一致を確認します。baseline にもv15の頭部加点は含まれます。

~~~sh
node bench/shibuya16.cjs > /tmp/shibuya16.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

[渋谷の21フレーム](results/shibuya16.json)の測定ではFFmpeg 7.1.5を使用しました。[通常再生](results/playback16.json)はChromiumで各8秒、v15、v16、v16、v15の順に測り、最後の16cはしきい値を連続で操作します。v15は[旧版のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/43035972e2d9380c269bc8d1f5c15fc7efb97d84)で生成した public フォルダーを --directory で指定します。処理時間やコマ落ちの数は実行環境によって変動します。

対応する環境ではVideoFrameの輝度面から長辺256画素の動き推定用画像を作り、検出用のカラー画像はWorkerで縮小します。1080pのI420で約3.1 MBの再利用バッファを使います。16 MiBを超える場合や非対応のブラウザーでは従来のCanvas経由で処理します。色変換の違いで動きの推定には差が生じ得ます。検出中のフレームを1枚、非同期で読み込み中のフレームを1枚までに制限します。
