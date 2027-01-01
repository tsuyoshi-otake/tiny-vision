# 再現手順

すべてリポジトリのルートから実行する。実測は Linux x86-64、AMD EPYC 9V74、GCC / G++ 14.2.0、GNU binutils 2.44、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、Node.js 24.24.0、sharp 0.35.6 の環境。比較スクリプトは Linux の CPU 0〜7 と `taskset` を使用する。再学習をする場合は数GBの作業領域を用意する。

## ビルドと検査

```bash
set -euo pipefail
work=$(mktemp -d)
(
  cd hl/large
  sha256sum -c results/frozen.sha256
  sh build.sh
  sha256sum -c results/frozen.sha256
  python3 -B verify.py | cmp - results/validation.json
  gcc -O3 -mavx2 -fno-strict-aliasing check_seeds.c -o "$work/check-seeds"
  "$work/check-seeds" | cmp - results/seeds.json
)
```

[ビルド](build.sh)は `model.bin` を実行ファイルに埋め込む。実行時には `person` だけで動く。500,000バイトを超えると停止する。ハッシュはコンパイラやリンカの違いで変わることがある。[検査](verify.py)は開発用 ELF との一致、命令種別、外部参照、異常入力と連続実行を確認する。[分岐検査](check_seeds.c)は32ビット符号なし積の下位32ビットと64ビットで計算した参照を使い、生成位置と演算種別を検証する。特徴量の格納間隔を変えた2通りの入力で、学習側の逐次評価と高速版の4本単位の得点和の一致も確認する。

幅、高さは各1〜640。標準入力からリトルエンディアンの uint32 の幅と高さ、続いて行順の RGBA を送る。標準出力は int32 の枠数と、その件数の x、y、幅、高さ、得点。得点は確率ではない。フレームは繰り返し送信できる。

```bash
python3 - example.jpg <<'PY'
import struct, subprocess, sys
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGBA')
assert max(im.size) <= 640
raw = struct.pack('<II', *im.size) + im.tobytes()
out = subprocess.check_output(['hl/large/person'], input=raw)
print(struct.unpack_from('<i', out)[0], list(struct.iter_unpack('<5i', out[4:])))
PY
```

## データと再学習

1. [第1回の写真の準備](../REPLAY.md)を実行し、同じシェルの `$work` に `fixed`、`fresh`、`trainset` を用意する。以降はその `$work` を使用する。
2. [第2回](../holdout2/README.md)と[第3回](../holdout3/README.md)の追加群を準備する。重複を確認するために使う。
3. [第4回の新しい200枚](../holdout4/README.md)を次のコマンドで取得・検査する。写真は同梱しない。

```bash
python3 -B hl/holdout4/rebuild.py --first "$work/fresh" --second "$work/fresh2" \
  --third "$work/fresh3" --fixed "$work/fixed" --trainset "$work/trainset" \
  --out "$work/fresh4"
cmp "$work/fresh4/audit.json" hl/holdout4/audit.json
```

配布済みファイルの比較だけなら以下の学習ブロックは省略できる。学習時には第2回の走査窓と一次判定のキャッシュを使う。作成済みの場合は最初の行を省く。学習とモデル選択に評価セットを入力する箇所はない。

```bash
bash hl/round2/retrain.sh "$work/trainset" "$work/run" "$work/round2"
OMP_NUM_THREADS=6 JOBS=6 bash hl/large/retrain.sh "$work/trainset" "$work/round2" "$work/large"
```

[学習スクリプト](retrain.sh)は判定用の森、四辺の補正、条件探索、複数の実行ファイルの開発評価、枠の統合を順に再現する。開発時の経過時間を除く探索結果と出力バイナリ、開発用180枚のTP・FPなどを照合する。

## 4方式の比較

```bash
out="$work/compare4"
bash hl/large/benchmark.sh "$work/fixed" "$work/fresh4" "$out" all
python3 -B hl/large/report.py "$out" "$out/results"
cmp "$out/results/accuracy.json" hl/large/results/accuracy.json
cmp "$out/results/per-image.csv" hl/large/results/per-image.csv
```

- [benchmark.sh](benchmark.sh) は `prepare`、`detect`、`fixed`、`fresh` の順で実行する。中断した速度計測は同一入力、同じ出力先で再開できる。`prepare` では v26.2 の同期予測を検査する。固定分の速度の比較には、同じ RGBA の[保存済み写真モードの時間](../wide/results/reference.json)を使用する。元の写真モードを再測定する場合は[第3回の手順](../wide/REPLAY.md)を用いる。
- [pool.cjs](pool.cjs) は比較対象の実行ファイルと撮影画像、復号結果のハッシュを確認し、全出力の枠、得点、順序が保存されたものと一致することを確かめる。速度は `$out/bench/fixed.json` と `$out/bench/fresh.json` に出る。実行環境と負荷により時間は変動する。
- [report.py](report.py) は各写真の正解と検出結果を再対応させ、[画像別のTP・FP](results/per-image.csv)と[区間推定を含む集計](results/accuracy.json)を出す。区間は写真を単位にペアで1万回復元抽出したパーセンタイル区間。合計時は各セットの枚数を固定して抽出する。
