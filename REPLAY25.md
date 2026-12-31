# tiny-vision 5K v25 の検証手順

v25の公開当時のビルドとハッシュは[コミット91600bf](https://github.com/tsuyoshi-otake/tiny-vision/tree/91600bf214923b091f024e3710e9769876a185ab)で照合できます。

v25は検出処理と学習済みの数値を維持し、配布ファイルの保存形式を変更しました。公開デモと単体HTMLには、同一の重み・設定・検出器が入っています。画面右上の「GitHub」はリポジトリを新しいタブで開きます。

## 配布物の容量

| 用途 | v24とv24.1 | v25 | 削減量 |
|---|---:|---:|---:|
| 重み・係数 | 4,764 B | 4,658 B | 106 B |
| 判定設定 | 144 B | 138 B | 6 B |
| 初期状態とCRC-32 | 8 B | 8 B | 0 B |
| 予約領域 | 1 B | 1 B | 0 B |
| **合計** | **4,917 B** | **4,805 B** | **112 B** |

5,000 Bまで残り195 Bです。検出器のJavaScriptは復元処理を含めて79,232 Bから79,874 Bになり、モデルとJavaScriptの合計は530 B増えました。5,000 Bの上限には重みと判定設定、復号に必要なヘッダーと予約領域を含めます。ブラウザーの実行コード、作業メモリ、デモ素材は別に計上します。

[圧縮処理](pack25.cjs)は、畳み込み係数の近隣の値や、追加検出器と基本検出器の係数の差を利用します。再判定用の係数と末尾の設定もまとめて適応型rANSで符号化します。[復号処理](person/compact25.js)は最初の4 Bから状態を読み、続く4 Bを展開後の5,334 B全体のCRC-32と照合します。設定を書き換えるときはビルド元を変更して再圧縮します。配布するJavaScriptと重みは同じ版を使ってください。

[READMEの49項目](README.md#重みと判定設定の内訳)と[デモの表](https://tsuyoshi-otake.github.io/tiny-vision/#model-size)は、復号中に各項目が実際に読み込んだバイト数を[同じコード](model-bytes.cjs)で集計しています。v24で末尾に追加した85 Bの判定は、新形式で70 Bを使います。係数60 B、倍率とバイアス8 B、設定2 Bです。

## 手元で検証する

Node.js 24.22.3、Python 3.12、NumPy、GNU coreutilsを使用しました。リポジトリのルートで実行します。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm install
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v25-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

- [構成部品との照合](eval/compact25.cjs)で、各部品の復元、再圧縮、入力配列のオフセット、WebAssemblyの有無を確認します。
- [旧版との比較](eval/parity25.cjs)では、v24の適応型rANSを展開し、旧形式の5本のRice符号列を別途復号します。v25と展開後の5,334 Bが完全に一致し、写真・追跡の14条件で出力が一致することを確認します。破損した入力も検査します。
- [容量表の検査](eval/bytes.cjs)で全49区間が連続し、合計が配布ファイルのサイズと一致することを確かめます。

## 写真の再計算

COCO val2017の固定200枚で高さ32画素以上の非群衆人物794人を対象に、スコアの高い検出からIoU 0.50以上で1対1に対応付けました。両版で正検出388人、誤検出128件、見逃し406人、F1は59.24%です。保存済みのYOLO11n-segは81.38%です。

標準設定で、固定200枚、追加300枚、人物注釈のない150枚の全検出結果を照合しました。位置、得点、順序も含めて650枚すべてが一致したため、[v24の予測と条件別集計](REPLAY24.md)を共用しています。人物写真500枚では正検出938人、誤検出319件、F1は57.74%です。背景150枚では52枚に83件の検出がありました。

[写真の準備](REPLAY14.md#写真から再計算する)に従い、TEACHとPEOPLE_ROOTを設定した環境で次の照合ができます。sharp 0.35.6を使用しました。eval/run.cjsのmetricsには過去の別条件の集計も含まれるため、固定200枚のF1には[共通の採点手順](REPLAY24.md)を使います。

~~~sh
node eval/run.cjs v25
node eval/empty.cjs v25
node - <<'JS'
const assert = require('node:assert/strict')
for (const split of ['val8', 'check8', 'bgtest8']) {
  const read = v => require('./results/v' + v + '-' + split + '.json').rows
  assert.deepEqual(read(25), read(24))
}
JS
~~~

[遮蔽を模擬した64枚の試験](results/visibility25.json)でも、同じ人物に対する最大IoUが一致しました。人物の下側30%を切ったときは40人、中央の25%を横帯で隠したときは33人を検出しました。RGBAに展開済みの写真の保存先を設定して実行します。

~~~sh
node eval/visibility.cjs --v25 3 > /tmp/visibility25.json
cmp /tmp/visibility25.json results/visibility25.json
~~~

## 渋谷の動画で動作を比べる

FFmpegでリポジトリ内の動画を展開します。渋谷素材は学習・動作確認用で、固定200枚の集計から除外しています。

~~~sh
node bench/shibuya24.cjs --v25
node bench/flow25.cjs
~~~

- [注釈付き21フレーム](results/shibuya25.json)では延べ478人中158人を検出し、誤検出は4件でした。2回の走査で、v24.1とv25の人物枠と得点が一致しました。
- [4区間での追跡試験](results/flow25.json)では、各60フレームから4フレームごとに512×288画素で検出し、毎秒60回の表示を模擬しました。検出60回で得た422枠の座標・得点・ID・軌跡、輝度画像240枚、表示576回の延べ4,392枠が一致しました。実際の表示速度は端末の動画デコード性能や負荷にも左右されます。
