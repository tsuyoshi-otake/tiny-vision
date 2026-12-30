# tiny-vision 5K v18 の再現手順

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
sha256sum --quiet -c results/v18-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v18.bin)は4,845 Bです。評価開始前に次の2ファイルを確定しました。

~~~text
9c386af10d0a7e0bd7bf0b5c793082a6abcc43ca654c35a13da35a567fe50bcb  release/tiny-vision-5k-v18.js
c1a2c239d7d6b85bcb31132a87c05aa9b1294d38994d0d92f6ac78cb169a8934  release/vision-5k-v18.bin
~~~

## 同じ重みを106 B小さく保存する

[v17](REPLAY17.md)の4,951 Bが4,845 Bになりました。[全37項目の内訳](README.md#重みと判定設定の内訳)には圧縮ヘッダーや予約領域も含めています。各係数と判定設定、入力画素から人物枠を作る手順はv17と同じです。

- [見逃し候補の係数](pack-rank.cjs)は611個の符号付き8ビット整数をRice符号で534 Bに圧縮し、末尾の浮動小数点4個はそのまま保存します。627 Bから550 Bに減ります。
- [追加検出B](train/focus15/redelta18.py)の3ビット差分はAの重みを基準にし、873 Bから844 Bに減ります。Aは312 Bです。元の2本の差分を引き算して8で割った余りを格納します。第3層のAは基本と同じなので、第4層と第5層の差分だけが変わります。
- [復号結果のテスト](eval/compact18.cjs)で、基本検出、A・Bの畳み込み、出力層、各再判定器、判定設定の一致を確認します。[容量の検算](eval/bytes.cjs)では3本のrANSストリームを別の実装で読み、各層が消費したバイト数を容量表と照合します。

差分を作り直すには、リポジトリのルートで次を実行します。入力は[従来の差分](person/deltas.bin)です。再学習は不要です。

~~~sh
python -B train/focus15/redelta18.py /tmp/deltas18.bin
cmp /tmp/deltas18.bin person/deltas18.bin
~~~

## 採用しなかった実験

元の検出器が見つけた人の左右で、追加検出A・Bと遠景用の格子から候補を選び、頭と肩の輪郭、位置関係など32項目を使う46 Bの判定器を試しました。COCO train2017の開発用617枚を写真単位で5分割し、3,711候補を使ってL2正則化付きロジスティック回帰を学習しました。開発用には人物注釈のない168枚も含みます。開発用全体で再学習した後に固定200枚と追加300枚で試し、両方を合わせた500枚でもF1が下がったため、配布版から除外しました。

| 写真 | 方式 | 正検出 | 誤検出 | 見逃し | F1 |
|---|---|---:|---:|---:|---:|
| 開発用617枚、5分割 | v17 | 950 | 384 | 869 | 60.2601% |
| 同上 | 左右の候補を追加 | 957 | 394 | 862 | 60.3785% |
| 固定200枚 | v17 | 385 | 144 | 409 | 58.2011% |
| 同上 | 左右の候補を追加 | 386 | 155 | 408 | 57.8277% |
| 合計500枚 | v17 | 925 | 333 | 1,067 | 56.9231% |
| 同上 | 左右の候補を追加 | 930 | 353 | 1,062 | 56.7939% |

500枚で隣り合う2人を両方検出した組は196組から198組になりました。手首が近い12組では8組のままです。試作の検出器は配布ファイルに含めていません。評価結果を見て採用を決めているため、未使用のデータに対する推定には限界があります。

開発用では左右反転した入力を高さ48画素から1回走査する方法も試しました。0.70以上の候補のうち既存の枠とIoU 0.36以上で重なるものを除いて追加すると、正検出は4人増え、誤検出は34件増えました。反転した枠を使った145 Bの誤検出抑制は、正検出を維持して誤検出を2件減らしました。改善が小さく走査時間も増えるため、採用を見送りました。

頭部から全身の位置を推定する追加の畳み込み層と、見逃しや小さい人物に重みを付けてBを学習し直す方法も試しました。開発用F1でv17を上回らなかったため、配布モデルには含めていません。渋谷の素材と左右反転した画像は、この比較や下記のCOCO評価には使っていません。

## 写真と動画の再評価
[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v18 val8
node eval/run.cjs v18 check8
node eval/empty.cjs v18
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node bench/rgba.cjs
node bench/fullscreen.cjs --boxes v18
node eval/visibility.cjs --v18 3 > /tmp/visibility18.json
cmp /tmp/visibility18.json results/visibility18.json
~~~

配布用の予測を作る際は、変更のないv13の基本検出を再利用し、追加検出は元の写真650枚からやり直しました。固定200枚の先頭30枚と各区分の先頭画像では、配布モデルを最初から実行し、座標とスコアを照合しました。各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の検出F1には[集計CSV](results/pose11-summary.csv)を使います。

[固定200枚と追加300枚の比較](README.md#yolo11n-segとの比較)に、[保存済みのYOLO11n-segの予測](results/yolo11-val8.json)と同じ採点基準を使いました。500枚の差の区間推定では、各区分の中で写真単位に復元抽出を5,000回行いました。

~~~sh
node bench/shibuya18.cjs > /tmp/shibuya18.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

[渋谷の21フレーム](results/shibuya18.json)はFFmpeg 7.1.5で切り出しました。[ブラウザーでの再生](results/playback18.json)ではChromiumで8秒ずつ、v17、v18、v18、v17の順に測りました。最後の18cではしきい値を連続で操作します。旧版は[v17のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/86f05b0e4c17513e5d0335e5b657e2950d57efe1)で生成した public フォルダーを --directory で指定します。時間やコマ落ちは測定時の負荷で変わります。
