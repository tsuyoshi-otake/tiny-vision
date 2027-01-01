# v26.3 HL 試作版の再現手順

[比較結果](README.md) · [新規40枚の選定](../holdout263/README.md)

すべてリポジトリのルートから実行する。確認環境は Linux x86-64、Node.js 24.24.0、sharp 0.35.6、Python 3.12、NumPy、WebAssembly SIMD。JPEG は同梱していない。公開版のファイルは上書きしない。

## 手元の写真を処理する

[単体 HTML](tiny-vision-5k-v26.3.html) をダウンロードして開き、「画像・動画を開く」から写真を選ぶ。CPU の標準設定で「写真の精度を優先」をオンにする。HTML は推論コードとモデルを内蔵し、サンプルメディアを含まない。Node.js の同期 API を使う例も示す。

```sh
npm install
node - example.jpg <<'JS'
const fs = require('node:fs')
const sharp = require('sharp')
const TinyVision = require('./hl/parity/tiny-vision-5k-v26.3.js')
const net = new TinyVision(fs.readFileSync('release/vision-5k-v26.bin'))
sharp(process.argv[2]).toColourspace('srgb').ensureAlpha().raw()
  .toBuffer({resolveWithObject:true})
  .then(({data,info})=>console.log(net.run(data,info.width,info.height)))
  .catch(e=>{ console.error(e); process.exitCode=1 })
JS
```

並列処理には [photo-pool.cjs](photo-pool.cjs) の `createPool(bytes,{threads:8})` を使う。同じプールでは画像を1枚ずつ `await pool.run(data,width,height)` に渡し、最後に `await pool.close()` で終了する。

## 画像を再取得せずに確認する

```sh
node hl/parity/build.cjs
node hl/parity/check-gate.cjs
python3 -B hl/parity/audit.py
```

[ビルド](build.cjs) は v26.2 の配布 JS、単体 HTML、プール、重みのハッシュを照合する。元のコードで置換点が一意であることを確認し、[探索結果](results/search.json) から規則を埋め込む。動的なソース評価は学習とテストだけで使う。ブラウザーでの推論に探索用データやファイルシステムは不要。

[監査スクリプト](audit.py) は [540枚の出力記録](results/outputs.jsonl.gz) を一時ディレクトリに展開し、入力・出力のダイジェスト、固定500枚の既存出力、ライブ比較90組、精度、画像別 CSV、再計測の画像 ID・順序・平均・区間を再確認する。元画像で推論をやり直す手順は下記。

## 規則の自動探索を再現する

[第1回のデータ準備](../REPLAY.md) に従い、絶対パス `$work` 以下に `trainset/labels.json` と `trainset/data` を用意する。学習用台帳のうち、先頭を0番として10枚に1枚の開発用180枚だけを使う。評価画像は使わない。

```sh
set -eu
node hl/parity/trace.cjs "$work/trainset" "$work/trace263"
node hl/parity/learn.cjs "$work/trainset" "$work/trace263" > "$work/search263.json"
cmp "$work/search263.json" hl/parity/results/search.json
node hl/parity/check-fallback.cjs "$work/trainset"
```

[記録処理](trace.cjs) では全探索を有効にした v26.2 で、各ビューの投票と格子の大きさを保存する。ファイルがない新しい作業先を使う。末尾に分担番号と分担数を指定すると並行処理も可能。[探索](learn.cjs) では後ろ2個を順序付きで選ぶ12通りを比較する。先頭2個の順序を入れ替えても省略判定は同じ。被写体の数や画像の大きさ、明暗、縦横の勾配など13特徴を対象に、各側24枚以上の分割を列挙する。左右で最小コストの順序を独立に選ぶので、全組合せの最小値と一致する。

## 固定500枚・新規40枚を処理する

固定 JPEG は [v26.2 と同じ2つの CSV](../../REPLAY26.2.md) に従い、`$work/fixed/data` に置く。[追加40枚](../holdout263/README.md) は `$work/fresh263` に用意する。v26.2 の既存記録がなければ、最初のコマンドで生成する。推論失敗後は同じ設定で再開できる。実測ではメモリの都合で同期の全件検証を分割し、一部を再実行した。全件検証時の時間は参考値とし、速度は次の独立した実行で測る。

```sh
node hl/baseline.cjs "$work/fixed/data" "$work/exp6/fixed/base"
node hl/parity/compare.cjs --threads 1 --batch 12 --out "$work/sync263" \
  --fixed "$work/fixed/data" --fresh "$work/fresh263" --base "$work/exp6/fixed/base"
python3 -B hl/parity/evaluate.py "$work/sync263" "$work/eval263"
for t in 8 1; do
  taskset -c 0-7 node --max-old-space-size=128 --max-semi-space-size=4 hl/parity/paired.cjs \
    "$work/sync263" "$work/fixed/data" "$work/fresh263/data" "$work/trainset/data" "$t" "$work/bench263-$t"
done
```

CPU 番号は環境に合わせる。計測は画像を交互に先行させる両版の実行で、同じ JPEG から復号済みの RGBA を使う。固定画像は CSV 順で先頭から10枚ごと、新規は全40枚。両版とも開発画像 313762 で温めてから10枚ずつ処理し、各バッチ後にプロセスを作り直す。時間を再現するときは新しい出力先を指定する。1スレッド側では両版の格子数も記録する。環境や CPU の負荷で結果は変動する。

## ブラウザーでの確認

```sh
npm install --no-save playwright@1.62.1
export CHROMIUM=/path/to/chromium
node hl/parity/check-browser.cjs "$work/trainset"
node hl/parity/check-html.cjs "$work/trainset"
```

Chromium 143 をオフラインで使用した。開発画像3枚の同期版・Web Worker 版・高速動画モード・同じフレームを2回入力した追跡とリセットの出力を照合した。別途、両単体 HTML で開発画像 313762 を選択し、どちらも1人と表示されることを確認した。ブラウザーの処理時間、実カメラ、長時間の動画、WebGPU は評価範囲外。
