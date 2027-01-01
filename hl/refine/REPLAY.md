# 再現手順

[結果と方式](README.md) · [配布ファイル一覧](results/parallel.sha256) · [検証コード](verify.py)

リポジトリのルートから実行する。確認環境は Linux x86-64、glibc、AVX2・F16C・FMA、WebAssembly SIMD、Node.js 24.24.0。入力は各辺1〜640画素の連続した RGBA8。写真の復号には sharp 0.35.6 を使う。1つのインスタンスへの呼び出しは順番に行う。

## 1枚を試す

Git の実行権限を保持した状態で試す。ZIP から展開した場合は `chmod +x hl/refine/shards hl/refine/verify-boxes hl/hybrid/propose` を実行する。

```bash
set -euo pipefail
npm install
(cd hl/refine && sha256sum -c results/parallel.sha256)
node - example.jpg <<'JS'
const sharp = require('sharp')
const {createParallel} = require('./hl/refine/parallel.cjs')
async function main() {
  const {data,info} = await sharp(process.argv[2])
    .resize(640,640,{fit:'inside',withoutEnlargement:true})
    .toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const engine = createParallel()
  try {
    console.log(await engine.run(data,info.width,info.height))
    console.log(engine.lastStats)
  } finally {
    await engine.close()
  }
}
main().catch(e=>{console.error(e);process.exitCode=1})
JS
```

得点は順位付けに使う実数で、負の値もある。座標と幅・高さは入力した RGBA 画像の画素単位。推論だけを別の場所で動かす場合は、[9ファイル](results/parallel.sha256)の相対パスを保つ。シェル変数 `bundle` に出力先が入る。

```bash
bundle=$(mktemp -d)
(
  cd hl/refine
  awk '{print $2}' results/parallel.sha256 | while read -r file; do
    target=$(realpath --relative-to=../.. "$file")
    install -D -m "$(stat -c %a "$file")" "$file" "$bundle/$target"
  done
)
du -ab "$bundle"
find "$bundle" -type f -printf '%s\n' | awk '{n+=$1} END {print NR,n}'
```

最後の行は `9 483047`。ディレクトリ自体のバイト数は含めない。上の実行例で sharp を使うのは RGBA の準備まで。

## 配布物と記録の検証

Python 3.12.16、GCC 14.2.0、GNU binutils 2.44 を使用した。再ビルドせずに照合する場合は最初の2行を省ける。

```bash
sh hl/refine/build.sh
python3 -B hl/refine/parallel-build.py
(cd hl/refine && sha256sum -c results/frozen.sha256 && sha256sum -c results/parallel.sha256)
python3 -B hl/refine/verify.py
```

[ビルド](build.sh)は [cnn.f16](cnn.f16) を追加 CNN に埋め込む。[並列版の生成](parallel-build.py)は[従来の HL](../hybrid/build.sh)と同じ規則・モデルを読み込み、縮尺別に分割し、局所確認と再判定の JavaScript を結合する。コンパイラや CPU が異なると生成物が変わり得る。検証はハッシュ、内蔵モデル、入力異常、連続処理、HL の直列・並列出力、計測記録の連鎖、画像別件数と集計を検査する。配布記録だけでは各画像の推論をやり直せないため、実画像での追試には次節の写真を用意する。

## 再学習

[写真の準備](../REPLAY.md)に従い、作業用の絶対パス `$work` に `trainset` を用意する。学習時は NumPy 2.3.5、Pillow 13.0.0、scikit-learn 1.8.0、PyTorch 2.16.0+cpu を使用した。学習と計測では十分な空き容量のある別の作業ディレクトリを使う。

```bash
bash hl/refine/retrain.sh "$work/trainset" "$work/retrain6"
python3 -B hl/refine/ceiling.py "$work/trainset" "$work/retrain6" > "$work/ceiling6.json"
cmp "$work/ceiling6.json" hl/refine/results/ceiling.json
```

[再学習スクリプト](retrain.sh)は従来の局所特徴と追加特徴を取り出し、回帰係数を学習し、候補パッチを生成して CNN を学習する。結果は作業ディレクトリに出力し、同梱の係数・重みとバイト単位で照合する。その後に同梱の推論器で開発用の探索と再実行を行う。学習環境が変わると完全一致しない場合がある。再試行で古いキャッシュが混ざらないよう空のディレクトリから始める。

[書き出し処理](export.py)では開発用2,324候補の同じ入力に対して、PyTorch の FP32 と C の FP16 重み版を照合した。絶対差の平均は0.000290、最大は0.004639。[学習記録](results/training.json)に各エポックの結果も収録した。

## 同一画像の精度・時間の再計測

[第1回](../REPLAY.md)の固定写真 `$work/fixed` と、[第6回の手順](../holdout6/README.md)の新規写真 `$work/fresh6` を使う。写真は同梱していない。再計測は CPU 0〜7 が使用できる Linux と Bash、taskset、flock が必要。計測中は他の重い処理を止めておく。

```bash
bash hl/refine/benchmark.sh "$work/fixed" "$work/fresh6" "$work/exp6"
python3 -B hl/refine/report.py "$work/exp6" "$work/exp6/results"
bash hl/refine/parallel-time.sh "$work/fixed" "$work/fresh6" "$work/exp6"
(cd "$work/exp6/parallel" && sha256sum -c fixed.sha256 fresh.sha256 spot.sha256)
```

初回の [benchmark.sh](benchmark.sh) は写真別予測と計測情報を保存し、[集計](report.py)は対応付けを再計算する。[parallel-time.sh](parallel-time.sh) はその記録を照合してから、並列版の出力が直列版と一致することを全件確認する。再計測した速度とハッシュは実行ごとに変わる。出力は `$work/exp6/results` の精度表と `$work/exp6/parallel` の時間記録に分かれる。

固定群は50枚ごと、新規群と固定先頭50枚の再測定は25枚ごとにプロセスを起動し、先頭画像で各方式を1回ウォームアップしてから計測する。固定群の v26.2 の時間は保存値を使う。並列計測は固定群の前回方式と全群の直列版の時間も初回計測から引き継ぐ。新規群と固定先頭50枚では、v26.2・前回の局所確認版・今回の並列版をその場で交互に測る。
