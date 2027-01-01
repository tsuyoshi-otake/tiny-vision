# 第2回の再現手順

リポジトリのルートから実行する。確認環境は Linux x86-64、AMD EPYC 9V74、AVX2、GCC / G++ 14.2.0、GNU binutils 2.44、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、Node.js 24.24.0、sharp 0.35.6。Bash、taskset と curl を使う。検出器の実行だけなら AVX2 に対応した Linux x86-64 で足りる。

## サイズと整数演算の検証

```sh
cd hl/round2
sha256sum -c results/frozen.sha256
sh build.sh
sha256sum -c results/frozen.sha256
python3 -B verify.py | cmp - results/validation.json
cd ../..
```

ビルドは5,000バイトを超えると停止する。コンパイラが違うと命令、サイズ、ハッシュが変わり得る。検証ではシンボル付きの ELF と配布ファイルの内容を照合し、命令一覧、外部参照、プロトコル、不正入力、繰り返し実行を検査する。

入出力は[第1回と同じ](../REPLAY.md)。幅と高さをリトルエンディアンの uint32 で送り、その後に各辺1〜640ピクセルの RGBA を行順で送る。出力は件数、続いて各枠の左上 x、y、幅、高さ、得点。どれもリトルエンディアン int32。得点は順位付け用で、確率ではない。同じプロセスに次の写真を渡せる。

```sh
python3 - example.jpg <<'PY'
import struct, subprocess, sys
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGBA')
assert max(im.size) <= 640
data = struct.pack('<II', *im.size) + im.tobytes()
raw = subprocess.check_output(['hl/round2/person'], input=data)
print(struct.unpack_from('<i', raw)[0], list(struct.iter_unpack('<5i', raw[4:])))
PY
```

## 画像と学習

[第1回の「写真を用意する」](../REPLAY.md)を実行し、同じシェルの `$work`、`fixed`、`fresh`、`trainset` を使う。写真は同梱しない。データの取得と作業用ファイルを合わせて数 GB の空きを確保する。

```sh
python3 -B hl/holdout2/rebuild.py --previous "$work/fresh" \
  --fixed "$work/fixed" --trainset "$work/trainset" --out "$work/fresh2"
bash hl/round2/retrain.sh "$work/trainset" "$work/run" "$work/round2"
```

- [追加200枚の選定と重複検査](../holdout2/README.md)は学習と独立して行う。`retrain.sh` の入力には評価画像を渡さない。
- `$work/run` がなければ第1回と同じ誤検出の収集を行う。すでに作成済みなら `samples0.npz`、`samples1.npz`、`samples2.npz` を再利用する。第2回の出力先 `$work/round2` には新しいディレクトリ名を使う。
- [再学習スクリプト](retrain.sh)は一次判定の再学習、候補の収集、決定木の学習、枠選択、判定条件の探索、8通りの実行ファイル評価を行う。生成したヘッダ、探索結果、採用したバイナリ、開発用の各段階の集計を照合する。
- 初期の単一セル版の探索も含める場合は同じコマンドに `REPLAY_SINGLE=1` を付ける。評価する検出器は同じ。配布版の再ビルドだけなら学習は不要。

## 画像ごとの比較

v26.2 の同期処理の結果を用意する。次の例は4プロセスで写真を分担する。`bench.sh` は利用できる CPU の先頭から最大8個を選ぶ。

```sh
set -euo pipefail
out="$work/comparison"
mkdir "$out"
baseline() {
  local i pid
  local -a jobs=()
  for i in 0 1 2 3; do
    node hl/baseline.cjs "$1" "$2" "$i" 4 "${@:3}" &
    jobs+=("$!")
  done
  for pid in "${jobs[@]}"; do wait "$pid"; done
}
baseline "$work/fixed" "$out/base"
baseline "$work/fresh2/data" "$out/new" "$work/fresh2/labels.json"
bash hl/round2/bench.sh "$work/fixed" "$work/fresh2" "$out" all
python3 -B hl/round2/bootstrap.py "$out/results/per-image.csv" > "$out/bootstrap.json"
cmp "$out/bootstrap.json" hl/round2/results/bootstrap.json
```

`bench.sh` が呼び出す [compare.cjs](../compare.cjs) は v26.2 の同期処理の保存結果と2種類の HL の出力を比較する。[parallel.cjs](../parallel.cjs) は写真モードの v26.2 と第2回を、1枚ずつ順番を交互に変えて計測する。[summarize.py](summarize.py) は写真ごとの正解対応、集計、ハッシュ、計測順序を再検査する。`pool.json` は対測定の記録で、`per-image.csv` の `pool_` 付き列が対応する。接頭辞のない各方式の時間は別の同期測定。時間は環境ごとに変化する。

速度比較のみ中断した場合は `pool.json` がないことを確認し、最後の `all` を `pool` に換えてから `summary` を実行する。一部の写真だけで速度倍率を算出しない。

## 確定した検出器の見逃しを追跡する

```sh
g++ -O3 -march=native -fno-strict-aliasing -shared -fPIC hl/round2/trace.cpp -o "$work/trace.so"
python3 -B hl/round2/trace.py "$work/trainset" "$work/trace.so" > "$out/trace.json"
python3 -B hl/round2/trace.py "$work/fixed" "$work/trace.so" fixed "$out" > "$out/trace-fixed.json"
python3 -B hl/round2/trace.py "$work/fresh2/data" "$work/trace.so" fresh "$out" > "$out/trace-fresh.json"
for name in trace trace-fixed trace-fresh; do
  cmp "$out/$name.json" "hl/round2/results/$name.json"
done
```

[trace.cpp](trace.cpp) は検査用であり、配布ファイルには入らない。開発写真は学習時と同じ Pillow、評価写真は比較時と同じ sharp で復号する。評価では RGBA の SHA-256 を確認し、途中の値から全出力枠と得点を順序も含めて再構成する。実測結果と一致しなければ停止する。
