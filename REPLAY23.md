# tiny-vision 5K v23 の再現手順

## 保存した検出結果から再計算する

Node.js 24.22.3、Python 3.12、NumPy、GNU coreutils を使いました。リポジトリのルートで実行します。集計には保存済みの予測を使います。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm install
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v23-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v23.bin)は4,832 Bです。[配布ファイル内の位置とバイト数](README.md#重みと判定設定の内訳)は、デモとREADMEの両方で同じ定義から生成しています。配布ファイルのSHA-256を示します。

~~~text
1a94f53931be8bb2ed33366b478fa95b797be26dd44ee4c6ae02279a2514de5e  release/tiny-vision-5k-v23.html
c7861794dffecfd21d84463466cf42064b9f95971f1cfdbc5d5049be658d0f5b  release/tiny-vision-5k-v23.js
f51e31c7ad5e624cf96a91e920f72428c3177c85b27b9f51810cd1c9430b6803  release/vision-5k-v23.bin
~~~

## 写真の評価と判定設定

固定200枚で高さ32画素以上の非群衆人物794人を対象に、IoU 0.50以上で検出と正解を1対1に対応させました。v23標準は正検出387人、誤検出128件、見逃し407人、F1は59.13%です。同じ画像と採点方法で[保存したYOLO11n-segの予測](results/yolo11-val8.json)は正検出647人、誤検出149件、見逃し147人、F1は81.38%です。設定の選択には開発用のCOCO写真617枚と[渋谷の学習素材](REPLAY13.md#渋谷の実写から教師データを作る)を使い、固定200枚、追加300枚、背景150枚は除外しました。これらの評価画像は以前の版から繰り返し使っています。

先頭4,827 Bは[v22](REPLAY22.md)のファイルと同一です。追加した5 Bと、対応する[写真用の採点](person/peers22.js)・[基本枠の再確認](person/filter20.js)・[動画の追加検出](person/scale.js)を確認できます。

~~~sh
cmp -n 4827 release/vision-5k-v22.bin release/vision-5k-v23.bin
od -An -t u1 -j 4827 release/vision-5k-v23.bin
node eval/scene23.cjs
node eval/video23.cjs
~~~

末尾は順に 2、35、2、3、20 です。動画では追加検出Aと基本検出の共通する第1〜3層を再利用します。動画のテストでは共通部分を別々に計算した結果、軽量再生とv22再生用の結果もそれぞれ照合します。

### 写真用の2つの変更を分けて再現する

[v20の準備手順](REPLAY20.md#開発用の学習と再現)の `node "$F/gen20.cjs"` まで終えた環境で、リポジトリのルートから実行します。

~~~sh
set -eu
export TV_ROOT="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$WORK"
node "$TV_ROOT/train/empty22/gen22.cjs"
node "$TV_ROOT/train/peers22/gen22.cjs"
python -B "$TV_ROOT/train/peers22/scene23.py" > scene23.csv
cmp scene23.csv "$TV_ROOT/results/scene23.csv"
~~~

比較は写真の標準設定で、全方式に基本検出0件時の再採点を含めます。`v22` は従来の標準設定です。`guard` は頭と追加検出の裏付けがともに弱い高さ75画素以上の基本枠に対してのみ再判定のしきい値を20%から35%に引き上げます。`small` は基本枠2件以上の写真で、高さ75画素未満の詳細候補を元の点数と再判定の平均で追加します。重複を除く際は、後で再判定により消える基本枠も残した状態で比較します。`v23` は両方の変更を含みます。

開発用617枚の写真を5分割し、各写真の予測には他の4分割で学び直した追加検出の判定器、枠補正、基本枠と詳細候補の再判定器を使います。分割0は写真の行番号を5で割った余り、続く20通りは乱数シード20と21で10回ずつ並べ替えた結果です。各回の写真は共通で、この開発用データを判定条件の選択にも使用しています。

[開発用の全結果](results/scene23.csv)のTP、FPは正検出と誤検出です。各条件の比較には同じ分割を使います。

### 開発用写真で見逃した人の内訳

[診断コード](train/peers22/diagnose23.py)は、開発用617枚での最初の5分割（分割0）を使い、v23標準の正検出975人、誤検出384件と[条件別集計](results/scene23.csv)の全件数を照合します。学習用の作業ディレクトリに `grids`、`raw_atss6`、`raw_focus2e10` を残しておき、上の `scene23.py` と同じ環境で実行します。

~~~sh
cd "$WORK"
python -B "$TV_ROOT/train/peers22/test_diagnose23.py"
python -B "$TV_ROOT/train/peers22/diagnose23.py" > misses23.csv
cmp misses23.csv "$TV_ROOT/results/misses23.csv"
~~~

見逃した844人について、正解とIoU 0.50以上で重なる枠がどの段階にあったかを調べました。すでに検出した人物との対応は固定します。1つの候補を2人に使っていないことは、各段階で最大マッチングを計算して確認します。

| 条件 | 見逃し | 候補あり | 基本枠と重複 | 平均化 | 近隣の枠で除外 | 上限 | 一致なし |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全体 | 844 | 387 | 37 | 7 | 120 | 91 | 202 |
| 高さ32〜74画素 | 395 | 150 | 6 | 3 | 46 | 59 | 131 |
| 高さが画像の60%以上 | 44 | 29 | 6 | 1 | 6 | 0 | 2 |
| 座位候補 | 36 | 16 | 4 | 1 | 8 | 4 | 3 |
| 画面端 | 139 | 71 | 7 | 2 | 14 | 6 | 39 |
| 隠れた関節点が3か所以上 | 149 | 67 | 9 | 2 | 27 | 13 | 31 |
| 別の人と重なる | 347 | 147 | 24 | 3 | 54 | 36 | 83 |
| 隣り合う人 | 322 | 152 | 21 | 4 | 56 | 29 | 60 |
| 手首が近い人 | 5 | 3 | 2 | 0 | 0 | 0 | 0 |

[全11行のCSV](results/misses23.csv)には各条件の対象人数と正検出数も含めました。各行は重複します。隣接と手首の行は該当する組に含まれる人を1人ずつ数えました。1人が複数の組に含まれても同じ行では1回です。手首の近さは手をつないでいるかどうかを直接示しません。

複数の候補が同じ人に対応するときは、表の左から順に最初に当てはまる列に1回だけ数えます。

1. **候補あり** は追加検出A・Bで基本枠との重複を除いた後の枠、または[詳細検出の再採点用に保存した枠](train/peers22/gen22.cjs)に一致するものがあります。採点、人数や高さによる条件、重複除去などを経て最終出力には残りませんでした。
2. **基本枠と重複** はA・Bでまとめた枠のうち、元の基本枠とIoU 0.36以上で重なり、再採点の前に除外されたものです。
3. **平均化** は同じ位置に集まる枠のうち、先頭の枠は一致しましたが、加重平均した後は一致しなかったものです。
4. **近隣の枠で除外** は近い位置の別の枠を先に採用したため、一致する枠が候補から外れたものです。
5. **上限** はAの通常・局所各15件、Bの15件（基本枠3人以上で32件）に達し、一致する枠まで処理が進まなかったものです。
6. **一致なし** は上記の詳細検出とA・Bの調査範囲に一致する枠がなかった人です。A・Bは縮尺ごとに最大60件を残し、各系統の上位350件までを調べます。

候補ありの387人を含め、642人には途中のどこかで正解と重なる枠がありました。これは正解を使って位置だけで選べる場合の上限です。実際の改善幅は誤検出を含めて別途評価する必要があります。

## 写真と動画の再評価

[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
for model in v23 v22fast v23fast
do
  node eval/run.cjs "$model" val8
  node eval/run.cjs "$model" check8
  node eval/empty.cjs "$model"
done
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node bench/fullscreen.cjs --boxes v23
node eval/visibility.cjs --v23 2 > /tmp/visibility23.json
cmp /tmp/visibility23.json results/visibility23.json
~~~

写真用は保存していた中間候補から予測を再計算し、全650枚で元画像のハッシュを検査してから、配布版の標準設定で得た全枠の座標、スコア、順序を照合しました。しきい値1.20は標準結果からの絞り込みです。「再確認しない」「遠景・混雑を優先」の分岐は変更していないため、v22の保存結果を使用します。3区分の各1枚目と102枚目は、これら3設定での単独実行とも照合しました。再生用はv22とv23でそれぞれ同じ静止画を読み込んで推論しました。プレーヤーでの縮小、追跡や補間は含みません。

各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の評価は[集計CSV](results/pose11-summary.csv)と[重なりなどの内訳](results/groups11-summary.csv)を使います。[差の区間](results/pose11-intervals.csv)は500枚での画像単位の対応付きブートストラップです。

### 動画の再生と検出

FFmpeg 7.1.5、PythonのPlaywright、Chromium 156（/usr/bin/chromium）を使用しました。比較用に[v22](https://github.com/tsuyoshi-otake/tiny-vision/tree/94ddc1394b22f2be48b2d522dad2629456956570)のリポジトリで `npm run pages` を実行し、生成された public フォルダーの絶対パスを BEFORE に指定します。

~~~sh
node bench/shibuya23.cjs > /tmp/shibuya23.json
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

[渋谷の21フレーム](results/shibuya23.json)では再生用の高速設定を使い、追跡前の枠を直接の注釈と照合しました。[ブラウザーの記録](results/playback23.json)は上記の順に22a、23a、23b、22b、23c、23d、22c、22d、23eです。各8秒間の測定で5回目の23cはしきい値を操作しています。枠の描画更新には補間が入ります。検出回数はWorkerから結果を受け取った回数です。時間とコマ落ちは環境や負荷で変わります。

[場面切り替え試験](results/seek23.json)では、停止中に「別方向」を押して32.05秒に移動し、縮小したフレームの画素差が31.92秒よりも32.24秒に近いことを確認しました。終端からのループ、読み込んでいない区間への移動、先頭からの再生も試し、初期化データと先頭の動画片の取得回数を記録しました。Safariの実機は未検証です。
