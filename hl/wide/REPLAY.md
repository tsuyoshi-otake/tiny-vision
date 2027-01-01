# 100 KB 版の再現手順

リポジトリのルートから Bash で実行する。配布用の [person](person) を動かすには AVX2 対応の Linux x86-64 が必要。再現時の環境は AMD EPYC 9V74、GCC と G++ 14.2.0、GNU binutils 2.44、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、Node.js 24.24.0、sharp 0.35.6。学習は OpenMP を使う。計測には `taskset` と `flock` を使い、CPU 0〜7 に固定する。

## 実行ファイルの検証

[モデル](model.bin)を埋め込み、推論コード込みの上限を **100,000バイト** に固定してビルドする。測定したファイルは97,920バイト。コンパイラやリンカーの違いでサイズとハッシュは変わり得る。

```bash
set -euo pipefail
(
  cd hl/wide
  sha256sum -c results/frozen.sha256
  sh build.sh
  sha256sum -c results/frozen.sha256
  python3 -B verify.py | cmp - results/validation.json
  checks=$(mktemp -d)
  gcc -O3 -mavx2 -fno-strict-aliasing -no-pie check_seeds.c -o "$checks/seeds"
  "$checks/seeds" | cmp - results/seeds.json
  g++ -O3 -mavx2 -fno-strict-aliasing check_hog.cpp -o "$checks/hog"
  "$checks/hog"
)
```

[verify.py](verify.py) は実行ファイルとシンボル付き ELF の一致、命令の許可リスト、外部参照の有無、モデルの埋め込み、異常入力と連続入力を検査する。[check_seeds.c](check_seeds.c) は65,536通りの種を16種類の入力で試し、符号なし32ビットの整数オーバーフローを使う特徴生成と、推論時に展開した分岐を照合する。さらに全1,344本の木で葉の得点を検査する。[check_hog.cpp](check_hog.cpp) は輝度、方向ヒストグラム、特徴の全16チャネル、外周のゼロと内積を第2回の実装と比較する。

### 写真を1枚渡す

幅と高さは各1〜640画素。標準入力にリトルエンディアンの uint32 で幅、高さを送り、行間に余白のない RGBA 各8ビットの画素列を続ける。アルファは読み飛ばす。標準出力はリトルエンディアンの int32 で件数、続いて各枠の左上 x、y、幅、高さ、整数得点。得点の高い順で、最大256件を返す。同じプロセスで次の画像を続けて処理できる。

```bash
python3 - example.jpg <<'PY'
import struct, subprocess, sys
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGBA')
assert max(im.size) <= 640
packet = struct.pack('<II', *im.size) + im.tobytes()
raw = subprocess.check_output(['hl/wide/person'], input=packet)
count, = struct.unpack_from('<i', raw)
assert len(raw) == 4 + 20 * count
print(count, list(struct.iter_unpack('<5i', raw[4:])))
PY
```

## 学習データと評価用の写真

写真は同梱しない。[第2回の再現手順](../round2/REPLAY.md)の「画像と学習」を先に完了し、同じシェルの `$work` を使う。第1回の写真の準備、[第2回追加群](../holdout2/README.md)の取得、`hl/round2/retrain.sh` の実行までが該当する。すでに実行済みなら次のディレクトリを再利用できる。

| パス | 内容 |
|---|---|
| `$work/trainset` | 学習1,620枚、開発180枚と正解枠 |
| `$work/round2` | 第2回の学習結果と候補ごとの特徴 |
| `$work/fixed` | val8 と check8 の固定500枚 |
| `$work/fresh` | 第1回の追加群と COCO の注釈 |
| `$work/fresh2` | 第2回追加群200枚 |

[第3回追加群の再現手順](../holdout3/README.md)に従い、別の200枚を取得して過去の台帳と重複を検査する。

```bash
python3 -B hl/holdout3/rebuild.py --first "$work/fresh" --second "$work/fresh2" \
  --fixed "$work/fixed" --trainset "$work/trainset" --out "$work/fresh3"
cmp "$work/fresh3/audit.json" hl/holdout3/audit.json
```

## 100 KB 版の再学習

再学習だけなら評価画像は不要。出力先 `$work/wide` は新しいディレクトリ名にする。

```bash
bash hl/wide/retrain.sh "$work/trainset" "$work/round2" "$work/wide"
```

[retrain.sh](retrain.sh) は第2回の `selected`、`train.patch`、`train.npy`、`dev.patch`、`dev.npy`、`quality.npy` をシンボリックリンクで参照する。4組の分類用の木と4辺の補正用の木を学習し、開発写真で木の本数、先頭32本での早期打ち切り条件、採用しきい値、重複抑制などを選ぶ。探索と[採用した設定](results/selected.json)を照合し、`model.bin`、`config.h`、最終的な `person` が配布版と一致するか検査する。計測時間は一致検査から除く。

次の例では第2回の開発用スクリプトを再利用する。このスクリプトは自身と同じ場所にある `person` を起動する。続いて開発写真を同じ順に2種類の特徴抽出器へ送り、全3,550段を照合する。

```bash
cp hl/round2/check_dev.py "$work/wide/frozen/check_dev.py"
PYTHONPATH="$PWD/hl" python3 -B "$work/wide/frozen/check_dev.py" "$work/trainset" \
  | cmp - hl/wide/results/development.json
g++ -O3 -mavx2 -fno-strict-aliasing hl/wide/check_hog.cpp -o "$work/check_hog"
python3 - "$work/trainset" <<'PY' | "$work/check_hog" --rgba
import json, struct, sys
from pathlib import Path
from PIL import Image
folder = Path(sys.argv[1])
for row in json.loads((folder/'labels.json').read_bytes())[::10]:
    with Image.open(folder/'data'/('%012d.jpg' % row['id'])) as im:
        sys.stdout.buffer.write(struct.pack('<II', *im.size))
        sys.stdout.buffer.write(im.convert('RGBA').tobytes())
PY
```

## 900枚の出力を保存する

第2回の比較結果を `exp2`、第3回を `exp3` に置く。初めて計測するときは次のように新しい出力先を用意する。すでに第2回の比較まで完了していれば、`exp2="$work/comparison"` として最初のブロックを省略できる。第2回の `base`、`new`、`newhl/fixed`、`newhl/fresh` が必要。

```bash
set -euo pipefail
exp2="$work/exp2"
mkdir "$exp2"
sha256sum -c hl/results/frozen.sha256
(cd hl/round2 && sha256sum -c results/frozen.sha256)
node hl/baseline.cjs "$work/fixed" "$exp2/base" 0 1
node hl/baseline.cjs "$work/fresh2/data" "$exp2/new" 0 1 "$work/fresh2/labels.json"
bash hl/round2/bench.sh "$work/fixed" "$work/fresh2" "$exp2" detect
```

[baseline.cjs](../baseline.cjs) は v26.2 の同期処理で写真ごとの出力を記録する。[compare.cjs](../compare.cjs) が同じ JPEG と復号後の RGBA の SHA-256 を照合する。次の4組は各1プロセスで実行する。出力先に既存の結果があると停止する。

```bash
set -euo pipefail
exp3="$work/exp3"
mkdir "$exp3"
mkdir "$exp3/third"
node hl/baseline.cjs "$work/fresh3/data" "$exp3/third/base" 0 1 "$work/fresh3/labels.json"
(
  export PART=0 N=1 SUM=0
  node hl/compare.cjs hl/wide/person "$work/fixed" "$exp2/base" "$exp3/fixed"
  node hl/compare.cjs hl/wide/person "$work/fresh2/data" "$exp2/new" \
    "$exp3/fresh" "$work/fresh2/labels.json"
  node hl/compare.cjs hl/round2/person "$work/fresh3/data" "$exp3/third/base" \
    "$exp3/third/small" "$work/fresh3/labels.json"
  node hl/compare.cjs hl/wide/person "$work/fresh3/data" "$exp3/third/base" \
    "$exp3/third/wide" "$work/fresh3/labels.json"
)
```

## 写真モードの処理時間と精度を集計する

```bash
bash hl/wide/benchmark.sh "$work/fixed" "$work/fresh2" "$exp2" "$exp3" reference
bash hl/wide/benchmark.sh "$work/fixed" "$work/fresh2" "$exp2" "$exp3" native
bash hl/wide/benchmark.sh - "$work/fresh3" - "$exp3" third
out="$exp3/results"
python3 -B hl/wide/report.py "$exp2" "$exp3" "$out"
cmp "$out/accuracy.json" hl/wide/results/accuracy.json
cmp "$out/per-image.csv" hl/wide/results/per-image.csv
```

[benchmark.sh](benchmark.sh) は `$exp3/bench` に途中経過と各測定の JSON を保存する。中断したときは同じ入力とコマンドで再開できる。ハッシュで連結した記録の欠損、設定の変更、出力の不一致があると停止する。

| 測定 | 写真 | 実行する方式 |
|---|---|---|
| `reference` | 固定500枚と fresh2 | v26.2 の8並列写真モードと第2回を交互に先行させる |
| `native` | 固定500枚と fresh2 | 第2回と第3回を交互に先行させる |
| `third` | fresh3 | 3方式すべてを同一の写真で実行し、6通りの順を繰り返す |

`summary.json` での v26.2 と第3回の比は別々の実行の合計時間から計算する。公開した [reference.json](results/reference.json) には第2回の中断前に照合済みだった631枚分と、再開後の69枚分を収録した。上の再現コマンドは過去のログを使わず全700枚を新たに測定する。[third.json](results/third.json) は200枚すべてを3方式で直接測定した。25枚ごとにプロセスを再起動し、各起動時に各方式を1回ずつ予備実行する。時間は実行環境と負荷により変動する。

[report.py](report.py) は保存した検出枠と正解枠の対応を再計算し、全900枚の ID の重複がないことを確認する。第2回と第3回の F1 差は写真を単位とした対のブートストラップで評価する。乱数の種は `20270103`、再抽出は各群1万回。900枚の合計では各群の枚数を保ったまま集計する。
