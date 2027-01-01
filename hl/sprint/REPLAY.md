# v26.4 の実行と再現手順

[検証結果](README.md) · [v26.3 の記録](../parity/README.md) · [評価画像の選定](../holdout263/README.md)

リポジトリのルートで実行する。計測環境は Linux x86-64、AMD EPYC 9V74、GCC 14.2.0、Node.js 24.24.0、sharp 0.35.6、Python 3.12 と NumPy。ブラウザーの動作確認には Chromium 143 と Playwright 1.62.1 を使った。

## 1枚試す

[単体 HTML](tiny-vision-5k-v26.4.html) を保存して開き、「画像・動画を開く」で写真を選択する。ブラウザーで使うモデルと WebAssembly は HTML に内蔵している。写真の標準設定は「写真の精度を優先」をオンにした状態。

Linux x86-64 の Node.js では、次の手順で専用の畳み込み処理を有効にできる。コンパイル済みアドオンは Git には含めていない。C++20 を使える g++ が必要。ビルドを省略した場合、または AVX2 非対応の場合は従来と同じ WASM を使う。SIMD が使えない場合は JavaScript に戻る。

```sh
npm install
node hl/sprint/build.cjs
sh hl/sprint/native.sh
node hl/sprint/detect.cjs --compare --threads 1 example.jpg
node hl/sprint/detect.cjs --compare --threads 8 example.jpg
```

`--compare` を付けると v26.2 も実行し、検出結果が違えばエラーで終了する。起動直後の1枚の所要時間には初期化の影響がある。複数の写真をまとめて指定できる。

`--threads 1` では同期処理を使う。`scan512` は AVX-512F、`scan256` は AVX2 の経路。CPU に合わせて選ぶ。`TINY_VISION_AVX2_ONLY=1` で AVX-512F を無効にし、`TINY_VISION_WASM_ONLY=1` でアドオン全体を無効にできる。アドオンは WASM の入力処理とメモリを使う。単独で人物検出は実行しない。

## 写真がなくてもできる検査

```sh
node hl/sprint/check-gate.cjs
python3 -B hl/sprint/archive.py
# 以下は native.sh の実行後、対応 CPU で実行
node hl/sprint/check-kernel.cjs
TINY_VISION_AVX2_ONLY=1 node hl/sprint/check-kernel.cjs
```

[合成テスト](check-gate.cjs) は3万場面ごとに1ビュー未実行の4条件と2ビュー未実行の6条件を照合する。省略したケースでは、元の追加枠判定が特徴抽出に到達しないことと、確定枠・回復枠の完全一致を検査する。

[カーネル比較](check-kernel.cjs) は124種類の格子形状で4通りの分岐を検査する。従来の WASM と同じ入力を使用し、残っている第2〜5層の活性値、出力数、上位セルの得点・回帰量・インデックス・特徴量をすべて比較する。第1層は後段に上書きされるため個別に検査していない。

[記録検査](archive.py) は3種類の圧縮記録を作業用ディレクトリに展開し、各レコードのハッシュ、3世代のソース、重み、凍結済みの画像別正解と出力、F1、速度、CPU 時間、区間推定を再確認する。保存された計測に使ったアドオンの SHA-256 は `8309268f0eb1b68981c1871d8d7c5ceb64d0aaa5749c0a5ce922f7046d03e0c9`。手元でビルドしたバイナリはツールチェーンにより異なる場合がある。実測を再集計する [report.py](report.py) は手元のバイナリを照合する。

## HL の探索を再現する

[データ準備](../REPLAY.md) に従い、絶対パス `$work` 以下に `trainset` を作る。[v26.3 の手順](../parity/REPLAY.md) で作成した180枚の全探索記録は再利用できる。画像台帳の先頭を0番として10枚に1枚を使う。

```sh
node hl/parity/trace.cjs "$work/trainset" "$work/trace263"
node hl/sprint/learn.cjs "$work/trainset" "$work/trace263" > "$work/search264.json"
cmp "$work/search264.json" hl/sprint/results/search.json
node hl/sprint/check-fallback.cjs "$work/trainset"
```

[探索処理](learn.cjs) では13特徴について両側に24枚以上残る分割を試し、後半の2ビューの順番を左右それぞれ12候補から選択する。前半2ビュー間で省略判定は発生しないため、その順序は固定した。分割しない12候補も含む。損失は共通走査を1回だけ数えた格子点数。CPU 実時間を直接最適化したものではない。

## 実画像を再評価する

[固定500枚](../../REPLAY26.2.md) の JPEG を `$work/fixed/data`、[追加40枚](../holdout263/README.md) を `$work/fresh263/data` に用意する。同じ ID の12桁のファイル名を使う。新しい出力先を用意し、Node.js で計測する。Linux で CPU 番号は実機に合わせる。

```bash
set -eu
out="$work/exp264"
run_bench() {
  cpus="$1"
  shift
  taskset -c "$cpus" node --max-old-space-size=100 --max-semi-space-size=4 hl/sprint/bench.cjs "$@" \
    --fixed "$work/fixed/data" --fresh "$work/fresh263/data" --train "$work/trainset/data" --out "$out"
}
for backend in native wasm; do
  run_bench 0-7 check --backend "$backend" --threads 1 --batch 15
done
run_bench 8 time --threads 1
run_bench 0-7 time --threads 8
python3 -B hl/sprint/report.py "$out" "$out/native" --backend native --timings 1 8
python3 -B hl/sprint/report.py "$out" "$out/wasm" --backend wasm --timings
# AVX2 経路の照合は専用ディレクトリで実行する
out="$work/avx264"
TINY_VISION_AVX2_ONLY=1 run_bench 0-7 check --backend native --threads 1 --batch 15
python3 -B hl/sprint/report.py "$out" "$out/avx2" --backend native --timings
```

[比較処理](bench.cjs) は前回の [540枚の出力記録](../parity/results/outputs.jsonl.gz) から JPEG と RGBA のハッシュを照合し、出力を厳密に比較する。全件検査は `--start` と `--end` で範囲を分割できる。全件検査は WASM を135枚ずつ4区間、ネイティブを90枚ずつ6区間に分けた。同期計測に論理 CPU 8、8並列に0〜7を割り当て、一部は同時に実行した。メモリ不足で中断した区間は完了済みの記録を照合して未完了分を再実行した。時間比較は固定群の先頭から10枚ごとに50枚と追加40枚全件で行う。3世代それぞれ別プロセスで開発画像 313762 を使って温め、10枚ずつ計測し、バッチごとに版の実行順を巡回する。写真の復号と描画は除く。CPU 時間はプロセス内の全スレッドの合計。同期では格子点の計数も全版共通で行う。

記録の `native` はアドオンの使用を示す。CPU 命令セットの強制指定は計測ファイル内に記録しないため、出力先を必ず分ける。計測のばらつきを抑えたい場合は、上記の例のように各計測を順に実行する。

## ブラウザー

```sh
npm install --no-save playwright@1.62.1
export CHROMIUM=/path/to/chromium
node hl/sprint/check-browser.cjs "$work/trainset"
taskset -c 8 node hl/sprint/time-browser.cjs "$work/fixed/data" "$work/fresh263/data" "$work/trainset/data"
```

[ブラウザー検査](check-browser.cjs) は開発画像3枚で写真検出と Web Worker、動画用検出と2フレームの追跡を比較する。別の開発画像を単体 HTML のファイル選択欄に渡し、検出枠と描画結果を比較する。[速度計測](time-browser.cjs) は90枚の先頭から5枚ごとの18枚を選択し、3世代の同期処理を別々のページで実行する。GPU や実カメラでの長時間の計測はしていない。
