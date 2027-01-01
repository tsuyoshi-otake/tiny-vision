# v26.5 の再現手順

[測定結果とバイナリ形式](README.md) · [v26.4 の検証](../sprint/REPLAY.md) · [探索で選んだ規則](../sprint/results/search.json)

リポジトリのルートで実行する。計測環境は Linux x86-64、AMD EPYC 9V74、Node.js 24.24.0、sharp 0.35.6、Python 3.12 と NumPy。ブラウザーは Chromium 143、Playwright 1.62.1。

## COCOのダウンロードなしで確認する

```sh
npm install
node hl/packed/build.cjs
node hl/packed/demo.cjs
node --test hl/packed/test.cjs
python3 -B hl/packed/report.py
```

[変換処理](pack.cjs)は既存の5,000 Bと学習時の探索結果を入力に取り、[復号処理](policy.js)は変換済みのモデルだけを読む。配布する JS には学習に使った JSON や変換前のモデルを同梱しない。v26.4 と同じ32ビット整数乗算のオーバーフローでサンプル座標を求める。

[テスト](test.cjs)で元の設定と全係数の一致、旧形式との取り違え、境界値、破損データの拒否を確認する。モデルの4 Bと検査値だけを変更し、同じ JS の探索順が変わることも確認する。1,024通りの設定を変換して旧デコーダーと照合し、合成画像10,000枚で探索順を比較する。同梱の写真と空白画像を同じバッファで交互に処理し、共有方式でも結果が混ざらず、入力画素も変化しないことを確認する。

[記録検証](report.py)は [WASM全件検査とNode.jsの実測値](results/photos.jsonl.gz)を読み、画像ID、画素ハッシュ、実行コードとモデルのハッシュ、出力、速度を再検査する。全出力と照合後、[既存の採点処理](../sprint/report.py)で人物検出のF1を再集計する。無効な記録の混入を避けるため、保存したネイティブ版の計測は同一ビルドのハッシュと命令セットに固定した。別環境で計測した生データは別ディレクトリに保存する。

## 手元の写真を試す

[単体HTML](tiny-vision-5k-v26.5.html)をダウンロードして開き、「画像・動画を開く」を選ぶ。「5,000 B」ボタンから取り出せるのは新しいT27H形式の重み。旧版のJSでは読めない。

Node.jsでの例。Linux x86-64で計測時と同じネイティブ処理を使う場合は、先に下記の `native.sh` と `cp` を実行する。同期処理は `model.run(data,width,height)`、並列処理では次のようにプールを使う。

```sh
node - samples/station.webp <<'JS'
const fs = require('node:fs')
const sharp = require('sharp')
const Model = require('./hl/packed/tiny-vision-5k-v26.5.js')
const {createPool} = require('./hl/packed/shared-pool.cjs')
const bytes = fs.readFileSync('hl/packed/vision-5k-v26.5.bin')
async function main() {
  const model = new Model(bytes)
  console.log(model.mix.policy)
  const {data,info:{width,height}} = await sharp(process.argv[2])
    .toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const pool = createPool(bytes,{model,threads:8})
  try { console.log(await pool.run(data,width,height)) }
  finally { await pool.close() }
}
main().catch(e=>{console.error(e);process.exitCode=1})
JS
```

## COCO と処理時間を再測定する

[データ準備](../sprint/REPLAY.md)に従い、固定500枚を `$work/fixed/data`、追加40枚を `$work/fresh263/data`、開発用画像を `$work/trainset/data` に置く。ファイル名は12桁のCOCO画像IDに `.jpg` を付ける。以下は Bash の例。CPU番号は実行環境に合わせる。

```bash
set -eu
out="$work/results265"
mkdir -p "$out"
sh hl/sprint/native.sh
cp hl/sprint/conv.node hl/packed/conv.node
node hl/packed/fallback.cjs "$work/trainset"
fixed="$work/fixed/data"
fresh="$work/fresh263/data"
train="$work/trainset/data"
common=(--out "$out" --fixed "$fixed" --fresh "$fresh" --train "$train")
node hl/packed/photos.cjs check "${common[@]}"
for pass in 0 1; do
  taskset -c 8 node --max-old-space-size=100 --max-semi-space-size=4 hl/packed/photos.cjs time --threads 1 --pass "$pass" "${common[@]}"
  taskset -c 0-7 node --max-old-space-size=80 --max-semi-space-size=2 hl/packed/photos.cjs time --threads 8 --pass "$pass" "${common[@]}"
done
for mode in plain shared; do
  taskset -c 0-7 node --max-old-space-size=100 --max-semi-space-size=4 hl/packed/isolated.cjs "$fixed" "$fresh" "$train" "$mode" > "$out/$mode.json"
done
npm install --no-save playwright@1.62.1
export CHROMIUM=/path/to/chromium
CHROMIUM="$CHROMIUM" taskset -c 7 node hl/packed/browser.cjs "$fixed" "$fresh" "$train" > "$out/browser.json"
node hl/packed/check-demo.cjs "$train" > "$out/demo.json"
```

- [全件検査](photos.cjs)は同一のJPEG・復号画素について、v26.4と照合済みの[検出結果](../parity/results/outputs.jsonl.gz)を基準に比較する。実測では `--start` と `--end` で90枚ずつ6区間に分割した。出力が完全な画像だけを保存し、中断した区間は同じコマンドで再開した。
- 速度比較は固定500枚の先頭から10枚ごとに50枚と追加40枚。各版を画像313762で2回ずつ事前実行してから、写真ごとに測定順を交互にし、2巡目は順序を逆にした。1並列では走査数も数えた。CPU時間はスレッドの合計。同期と8並列を別の論理CPUに固定し、一部で並行実行した。メモリ不足で同期の1巡目を33枚の後に再開した。
- [個別起動の比較](isolated.cjs)では同時に1版だけをメモリに載せた。写真10枚ごとにプロセスを起動し、各プロセスで開発用画像を1回使ってから計測。各組で2巡目の順序を逆転した。通常の転送と、v26.5のみ共有メモリを使う実験を分けた。
- [ブラウザーの比較](browser.cjs)は90枚の先頭から5枚ごとの18枚。6枚ごとに新しいブラウザーで開発用画像を1回使い、2巡目は各組の順序を逆転した。すべての計測で画像復号・描画・事前実行を除く。[単体HTMLの検証](check-demo.cjs)では別途、開発用画像をブラウザーで開き、描画と検出結果、モデルの保存を確認した。
- 時間の変化率は合計時間の比から1を引いた値。Node.jsの95%区間は2巡分をまとめ、固定群と追加群のそれぞれで10枚単位の組を復元抽出して10,000回計算した。別のCPUや入力分布での速度を保証するものではない。
