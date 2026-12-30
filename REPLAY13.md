# tiny-vision 5K v13 の検証手順

## ビルドと再集計

Node.js 24、Python 3.12、NumPy 2.3.5、GNU coreutils を使用しました。推論の再実行以外は保存済みのデータを使えます。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm run build
npm test
npm run pages
node eval/pages.cjs
sha256sum --quiet -c results/v13-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

v13では [v12 の人物検出用の先頭3,045バイト](release/vision-5k-v12.bin) をそのまま使います。旧形式との共通部分には現在使わない判定強度の1バイトも含めました。末尾のマスク用の係数496バイトと判定設定4バイトを外し、候補の採点からマスクの輪郭に応じた加点・減点を削除しました。WebAssemblyの畳み込みは一度に処理する幅を4列から2列にし、活性化関数を隣り合う2要素ずつ計算します。配布版のJavaScriptとHTMLにはマスク推論のコードがありません。旧版のマスク付きの計測は [v12のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/5f34c6545f7ea0ae8edd47635e78e78ba32b08d6) で再現できます。

## COCOと検出F1

[評価用写真の復元](REPLAY12.md#coco-の写真から推論をやり直す) に従い、`PEOPLE_ROOT`、`TEACH`、`RGBA` を設定して、`python -B eval/groups11.py --extract "$PEOPLE_ROOT/pose11"` の行まで実行します。以降は以下のコマンドを使用します。v13の記録には立位条件での検出結果と全検出枠を保存します。全姿勢のF1には、保存した枠を改めて高さ32画素以上の非群衆人物に対応付けた `pose11-summary.csv` を使用します。

~~~sh
node eval/run.cjs v13 val8
node eval/run.cjs v13 check8
node eval/empty.cjs v13
python -B eval/pose11.py
python -B eval/groups11.py
python -B eval/paired11.py
node bench/rgba.cjs
node eval/visibility.cjs --v13 3 > /tmp/visibility13.json
cmp /tmp/visibility13.json results/visibility13.json
~~~

`v13` は写真の初期設定、`v131.2` はその出力をスコア1.20以上に絞った場合です。[YOLO11n-seg](bench/YOLO11.md) は同じ200枚の保存済み予測です。誤検出の計算には対象外の人物とIoU 0.50以上の検出を含めません。しきい値0.70での差は500枚を区分ごとに写真単位で5,000回再抽出して集計します。画面端や遮蔽の条件は [groups11.py](eval/groups11.py) と [前版の手順](REPLAY12.md) にあります。

人工的に遮蔽を加える試験では、固定200枚のうち先頭64枚の最も大きな立位の人を対象にします。`--v13` は [v12のIoU](results/visibility12.json) を写真のキーと切断位置を照合して再利用します。v12から再計算するには同じコマンドから `--v13` を外して v12 のJSONを作成します。この試験の対象とCOCOで元から隠れている人の集計は別です。

## v12で見逃しが起きた段階を調べる

~~~sh
node eval/stages.cjs "$PEOPLE_ROOT/pose11/val8.json" /tmp/stages.json
cmp /tmp/stages.json results/v12-stages.json
~~~

[計測コード](eval/stages.cjs) は [v12の全488出力](results/v12-val8.json) の座標とスコアが完全に一致することを確認します。[記録](results/v12-stages.json) の `covered` は各段階でIoU 0.50以上の候補が1つでもあった人の数です。初期候補は各縮尺で上位60件に制限した後です。位置の補正で対応関係が変わるため、途中で見失っても後で再び一致することがあります。

| 段階 | 全794人 | 小さい258人 |
|---|---:|---:|
| 初期候補 | 716 | 193 |
| 走査ごとに上位350件 | 709 | 191 |
| 近い枠の統合後 | 619 | 142 |
| 局所特徴と輪郭で採点・位置補正後 | 520 | 104 |
| 通常・追加走査の判定候補 | 503 | 97 |
| 各分岐でのしきい値通過後 | 382 | 50 |
| 出力枠 | 372 | 49 |
| 1対1対応後 | 367 | 49 |

最後の行だけは同じ検出を複数の人に使えません。ここからしきい値を緩めた場合の誤検出やF1は推定できません。

## 渋谷の実写から教師データを作る

[注釈の範囲と素材の利用条件](corpus/SHIBUYA.md) を参照してください。FFmpeg、sharp、Python 3.12を使います。

~~~sh
npm install --no-package-lock
python -B corpus/shibuya.py /tmp/shibuya --flip
python -B eval/shibuya.py /tmp/shibuya
~~~

[開発用データを使う再学習](REPLAY12.md#v12で加えた2つの分類器の学習) で `/tmp/tv11/detail12.json` を用意すると、追加学習の実験も再現できます。配布済みの重みの変更を避けるため、出力には新しいファイル名を使用します。

~~~sh
node train/shibuya.cjs /tmp/shibuya /tmp/shibuya-examples.json
python -B train/shibuya.py /tmp/tv11/detail12.json /tmp/shibuya-examples.json /tmp/shibuya-experiment.bin
~~~

v12の写真設定で、反転前のデモ素材24枚の566枠のうち248枠と1対1で対応しました。これは学習素材の調査です。反転版を含む48枚から、採用済みの候補と追加候補を合わせて871件、うち正例674件を得ました。正解に一致しない枠の面積の半分以上が1つの保留領域に含まれている場合は学習から除きます。

v12の第2段の分類器のみを再学習し、開発用の601枚を固定順に5分割して、保留した組の追加候補計3,906件で平均対数損失を比較しました。デモ素材は常に学習側に置きます。判定マージンを加える前の量子化後の出力で、小さい値ほど良い指標です。開発用の写真だけで0.318332、元のデモ24枚を追加すると0.319328、反転も合わせた48枚を追加すると0.323026でした。元の検出器の調整にも使った開発写真の比較で、独立な評価ではありません。新しい係数はv13に採用していません。

## 速度の比較

~~~sh
node bench/fullscreen.cjs --boxes v12 v13
python -B bench/playback.py
python -B bench/playback.py --controls
~~~

Node.js ではRGBA配列から人物枠が返るまでを比較します。v12でも出力マスクの生成を切り、検出器内部の採点には従来の輪郭補正が残ります。3回の予備実行後、先頭30枚を各1回処理し、出力を保存済みの座標・スコアと照合します。動画では Chromium と Python の Playwright を使い、`public/` をローカル配信します。通常再生としきい値を操作する場合について、毎回8秒ずつ測定します。画面上の位置の更新と推論の回数を分け、各コマンドが標準出力に書き出すJSONを順番に配列にまとめて保存します。
