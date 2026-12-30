# tiny-vision 5K v20 の再現手順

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
sha256sum --quiet -c results/v20-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v20.bin)は4,977 Bです。次の2ファイルで検出と再確認の有無を検証しました。

~~~text
88e201f6ec999069ceae8cd4f11afc89ab53558b18389b3196c3e634cb64e999  release/tiny-vision-5k-v20.js
f4e3eecec7b013d3d73418f21bbf6d02fe70a669b8e64d1146cd99ce24e791e9  release/vision-5k-v20.bin
~~~

## 基本検出の再確認

[v19の重み](release/vision-5k-v19.bin)の4,849 Bに、次の128 Bを追加しました。[全42項目の内訳](README.md#重みと判定設定の内訳)はデモ、単体HTMLと同じファイルから生成します。

| 位置 | 容量 | 内容 |
|---|---:|---|
| 4849〜4964 | 116 B | 符号付き8ビット係数135個をRice符号で可逆圧縮 |
| 4965〜4968 | 4 B | 係数の倍率、32ビット浮動小数点 |
| 4969〜4972 | 4 B | バイアス、32ビット浮動小数点 |
| 4973 | 1 B | 画像の高さの60%以上の枠を保護 |
| 4974 | 1 B | 採用する推定値の下限20% |
| 4975 | 1 B | 画像端までの距離が枠幅または枠高の2%未満の枠を保護 |
| 4976 | 1 B | 基本のスコアが1.70以上の枠を保護 |

[再確認の計算](person/filter20.js)には、頭部、外見、近くの枠との位置関係など55項目、追加検出の4系統との一致度32項目、AとBの畳み込み特徴の平均と差48項目を使います。スコア0.70以上の基本検出のうち、表の保護条件に該当しない枠を対象にします。位置と大きさを補正する前の特徴を使い、[重複を取り除いた後](person/scale.js)で枠を選別します。追加検出が新たに見つけた枠と、再生中の高速検出には適用しません。

20%は再確認用ロジスティック回帰の判定境界です。デモのしきい値0.70は各枠の検出スコアに適用します。2つの数値の尺度は異なります。[動作試験](eval/filter20.cjs)は低い推定値を強制して、保護条件、オフの挙動、係数の完全一致を検証します。

## 開発用の学習と再現

[v19の手順](REPLAY19.md#開発用の比較を再現する)と同じ環境と作業ディレクトリで実行します。入力の写真と格子はv19と共通です。

~~~sh
set -eu
cd "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
node "$F/gen20.cjs"
python -B "$F/filter20.py" --repeat --output filter20.bin
cmp filter20.bin "$F/../../person/filter20.bin"
~~~

[特徴抽出](train/focus15/gen20.cjs)で、開発用のCOCO train2017の617枚から基本検出1,247枠を取り出しました。[学習](train/focus15/filter20.py)は写真単位で5分割し、各写真の判定に残り4分割の係数を使います。特徴は基本検出と再採点前の格子から計算し、追加検出の再判定器の学習後スコアを使いません。配布用の係数は最後に開発用全体で学習します。渋谷の素材や反転画像はこの学習にもCOCO評価にも含めていません。

| 開発用617枚 | 正検出 | 誤検出 | 見逃し | F1 |
|---|---:|---:|---:|---:|
| 再確認オフ | 958 | 395 | 861 | 60.4035% |
| 再確認オン | 958 | 389 | 861 | 60.5180% |

最初の分割では各組で誤検出が1、1、2、1、1件減りました。分け方への依存を確かめるため、乱数シード20で写真を並べ替える5分割を10回追加しました。全11回で、再確認によって除外される基本枠は、正解と対応している枠が平均1.64件、対応しない枠が平均8.27件です。これは枠の補正や追加検出を含む最終結果の差とは区別します。複数案を比較して方式を選んだため、開発用の数値だけで汎化性能は判断できません。

## 評価での変化

| 評価用 | 再確認 | 正検出 | 誤検出 | 見逃し | F1 |
|---|---|---:|---:|---:|---:|
| 固定200枚 | オフ | 387 | 144 | 407 | 58.42% |
| 同上 | オン | 385 | 132 | 409 | 58.73% |
| 追加300枚 | オフ | 544 | 193 | 654 | 56.23% |
| 同上 | オン | 537 | 186 | 661 | 55.91% |
| 合計500枚 | オフ | 931 | 337 | 1,061 | 57.12% |
| 同上 | オン | 922 | 318 | 1,070 | 57.05% |

固定200枚ではF1が上がり、追加300枚では下がりました。500枚での差は−0.0621ポイント、[写真単位の再標本化による95%区間](results/pose11-intervals.csv)は−0.4016〜+0.2568ポイントです。評価用の写真は各版で繰り返し使用しています。

再確認用の重みと設定は評価前に固定しました。結果の確認後、見逃しを抑えたい場合に再確認を切れるようにし、同じ写真を両設定で処理しました。しきい値0.70で、オフではv19の保存済み予測、オンでは切り替えを加える前の予測と全650枚の座標とスコアが一致しました。デモの[キャッシュ](demo/still.js)も設定ごとに分けています。

## 写真と動画の再評価
[写真の準備](REPLAY14.md#写真から再計算する)に沿って TEACH、PEOPLE_ROOT、RGBA を設定します。sharp 0.35.6 が必要です。予測を更新するので再計算用のコピーで実行します。

~~~sh
node eval/run.cjs v20 val8
node eval/run.cjs v20 check8
node eval/empty.cjs v20
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
node bench/rgba.cjs
node bench/fullscreen.cjs --boxes v20
node eval/visibility.cjs --v20 4 > /tmp/visibility20.json
cmp /tmp/visibility20.json results/visibility20.json
~~~

配布用の予測を作る際は、変更のないv13の基本検出を再利用し、追加検出は元の写真650枚からやり直しました。固定200枚の先頭30枚と各区分の先頭画像では、配布モデルを最初から実行し、座標とスコアを照合しました。各予測JSONの metrics は旧来の立位中心の基準です。全姿勢の検出F1には[集計CSV](results/pose11-summary.csv)を使います。

[固定200枚と追加300枚の比較](README.md#yolo11n-segとの比較)に、[保存済みのYOLO11n-segの予測](results/yolo11-val8.json)と同じ採点基準を使いました。500枚の差の区間推定では、各区分の中で写真単位に復元抽出を5,000回行いました。

~~~sh
node bench/shibuya20.cjs > /tmp/shibuya20.json
npm run pages
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

[渋谷の21フレーム](results/shibuya20.json)はFFmpeg 7.1.5で切り出しました。[ブラウザーでの再生](results/playback20.json)ではChromiumで8秒ずつ、v19、v20、v20、v19の順に測りました。最後の20cではしきい値を連続で操作します。旧版は[v19のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/f1dab219898d9c996b42636fe20c7af4f481e678)で生成した public フォルダーを --directory で指定します。時間やコマ落ちは測定時の負荷で変わります。
