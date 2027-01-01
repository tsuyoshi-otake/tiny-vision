# 写真1枚の推論・再学習・評価の手順

[実験結果](README.md) · [推論一式の SHA-256](results/fast.sha256) · [追加200枚の選定](../holdout7/README.md)

リポジトリのルートで実行する。確認環境は Linux x86-64、glibc、AVX2・F16C・FMA、WebAssembly SIMD、Node.js 24.24.0。写真の復号には sharp 0.35.6 を使用した。展開した ZIP で実行権限が失われていたら `chmod +x hl/expand/{scout,verify-boxes} hl/refine/{shards,verify-boxes} hl/hybrid/propose` を実行する。

## 1枚を検出する

```bash
set -euo pipefail
npm install
(cd hl/expand && sha256sum -c results/fast.sha256)
node - example.jpg <<'JS'
const sharp = require('sharp')
const {createExpanded} = require('./hl/expand/fast.cjs')
async function main() {
  const {data,info} = await sharp(process.argv[2])
    .resize(640,640,{fit:'inside',withoutEnlargement:true})
    .toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const model = createExpanded()
  try {
    console.log(await model.run(data,info.width,info.height))
    console.log(model.lastStats)
  } finally {
    await model.close()
  }
}
main().catch(e=>{console.error(e);process.exitCode=1})
JS
```

入力は各辺1〜640画素の RGBA8 で行末パディングなし。1つのインスタンスでは順番に処理する。出力の左上座標と幅・高さは渡した画像上の画素単位。得点は順位付け用の実数で、負の値を取る。各フレームの `lastStats` で候補数・局所探索回数・確認した枠数などを確認できる。並列に実行する処理の所要時間は重複する。

## 推論用の8ファイルだけを取り出す

```bash
bundle=$(mktemp -d)
(
  cd hl/expand
  awk '{print $2}' results/fast.sha256 | while read -r file; do
    dest=$(realpath --relative-to=../.. "$file")
    install -D -m "$(stat -c %a "$file")" "$file" "$bundle/$dest"
  done
)
find "$bundle" -type f -printf '%s\n' | awk '{n+=$1} END {print NR,n}'
```

出力は `8 489009`。相対ディレクトリ構成を維持し、RGBA8 の入力を用意すれば上のサンプルと同じ API を使用できる。

## 保存した数値の再集計・ビルド

Python 3.12.16、NumPy 2.3.5、GCC 14.2.0、GNU binutils 2.44 で確認した。[台帳検査](verify-ledgers.py)は画像を再取得せず、モデルのハッシュ、計測順、画像 ID、計測時間、画像別の件数、集計値とブートストラップ区間を確認する。

```bash
python3 -B hl/expand/verify-ledgers.py
python3 -B hl/expand/build.py
python3 -B hl/expand/verify-fast.py
build=$(mktemp -d)
cp hl/expand/cnn.f16 "$build/"
bash hl/expand/verifier.sh "$build"
cmp "$build/bin/verify-boxes" hl/expand/verify-boxes
(cd hl/expand && sha256sum -c results/fast.sha256)
```

[HL のビルド](build.py)では従来のソースと学習済み木を読み、探索条件と並列化部分を組み込む。追加 CNN の [ビルド](verifier.sh) には前回の C 実装と今回の FP16 重みを使う。別のツールチェーンではバイナリが異なる場合がある。

## 再学習する

[第1回](../REPLAY.md)の手順で作業用の絶対パス `$work` に `trainset` を作る。追加で Pillow 13.0.0、scikit-learn 1.8.0、PyTorch 2.16.0+cpu を使う。前回の FP32 チェックポイントがあれば最初の行は省ける。再学習には新しい空の作業ディレクトリを使う。

```bash
bash hl/refine/retrain.sh "$work/trainset" "$work/retrain6"
bash hl/expand/retrain.sh "$work/trainset" "$work/retrain7" "$work/retrain6/best.pt"
```

[再学習処理](retrain.sh)は以下の順で同梱の測定対象との一致を確認する。浮動小数点の丸めやライブラリの違いで再学習結果が異なると、バイト単位の比較で停止する。

1. [候補を抽出](extract.sh)し、開発用180枚で[最大対応数](coverage.py)と候補キャッシュを照合する。
2. [候補の判定と補正](fit.py)を学習して `head.f16` と比較する。
3. [追加 CNN の入力](patches.cjs)を生成し、[前回の重みを初期値として学習](tune.py)する。FP16 への変換後に重みと実行ファイルを照合する。
4. [判定条件を探索](develop.cjs)し、前回の CNN と今回の CNN の両方で開発用の集計を照合する。最終設定で全180枚の推論を再実行する。

候補数の比較は以下で再実行できる。追加 CNN の再学習前の比較なので、第6回の実行ファイルと `results/prior-search.json` の選択値を使用した。[保存値](results/variants.json)に各条件を記載した。

```bash
for cfg in '{"start":0}' '{"limit":20}' '{"full":10,"limit":32,"start":6.8,"step":1.31}' '{"limit":36,"start":7.2,"step":1.25}' '{}'; do
  node hl/expand/develop.cjs "$work/trainset" "$work/retrain7" variant "$cfg" "$PWD/hl/refine/verify-boxes"
done
```

## 固定500枚と新規200枚で評価する

[第6回](../refine/REPLAY.md)の評価で作成した `$work/exp6/fixed/base` と `$work/exp6/fixed/refined` を使用する。前者は v26.2、後者は前回版の検出結果。第6回の固定評価だけを用意する場合は、[前回の計測](../refine/benchmark.sh)で `prepare` と `fixed` を順に指定する。新規画像は[第7回の手順](../holdout7/README.md)で用意する。元の JPEG は同梱していない。

```bash
export EXP6="$work/exp6"
PREP_CPUS=0-2 bash hl/expand/benchmark.sh "$work/fixed" "$work/fresh7" "$work/exp7" all
python3 -B hl/expand/report.py "$work/exp7" "$work/exp7/results"
bash hl/expand/fast-time.sh "$work/fixed" "$work/fresh7" "$work/exp7" all
```

[計測](benchmark.sh)には CPU 0〜7、Bash、taskset、flock が必要。停止した場合は同じパスとコマンドで再開できる。固定500枚では前回のすべての検出結果を照合し、v26.2 は従来の時間記録を使用する。新規200枚と固定の先頭50枚では3方式を実測する。再実行時の時間と台帳ハッシュは毎回変わる。出力は `$work/exp7/bench` に3台帳、`$work/exp7/results` に集計と画像別 CSV が生成される。

[高速化後の再計測](fast-time.sh)は `$work/exp7/fast` に各群の時間を記録する。写真単位で最初の版と出力が一致しなければ停止する。固定500枚では高速版だけを再実行し、新規200枚と先頭50枚では v26.2 と前回版も同じ順序で再実行する。
