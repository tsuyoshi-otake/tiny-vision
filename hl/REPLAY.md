# 再現手順

リポジトリのルートから実行する。確認環境は Linux x86-64、AMD EPYC 9V74、AVX2、GCC / G++ 14.2.0、GNU binutils 2.44、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、Node.js 24.24.0、sharp 0.35.6。データの取得には curl、計測には taskset と Bash を使う。外部ライブラリを使うのはデータ準備、学習、比較とテストで、検出器本体は単体で起動する。

## 配布ファイルを検証する

```sh
sha256sum -c hl/results/frozen.sha256
sh hl/build.sh
sha256sum -c hl/results/frozen.sha256
python3 hl/verify.py
```

[ビルド](build.sh)はロードする2セグメントと非実行スタックのプログラムヘッダーを残し、実行に不要なセクション表とシンボル等を除く。[検査](verify.py)は実行ファイルのハッシュ、デバッグ用 ELF とのロード領域の一致、命令一覧、未解決シンボル、入力異常、連続フレームでの再現性を確認する。コンパイラが違うと命令やサイズが変わり得るため、配布したものと違うバイナリは検査で停止する。

入力は標準入力へのリトルエンディアン uint32 の幅、高さ、続いて左上から行順に並べた RGBA 各8ビット。各辺1〜640画素、行間の余白なし。アルファは読み飛ばす。出力は標準出力へのリトルエンディアン int32 の件数、その後に各枠の左上 x、y、幅、高さ、整数得点を int32 で順に並べる。得点は確率ではない。次の写真も同じプロセスで処理できる。JPEG などからの変換は呼び出し側が行う。

```sh
python3 - example.jpg <<'PY'
import struct, subprocess, sys
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGBA')
assert max(im.size) <= 640
packet = struct.pack('<II', *im.size) + im.tobytes()
reply = subprocess.check_output(['hl/person'], input=packet)
print(struct.unpack_from('<i', reply)[0], list(struct.iter_unpack('<5i', reply[4:])))
PY
```

## 写真を用意する

写真は同梱しない。初回は下記の各コマンドが取得と照合を行う。再実行時も既存ファイルのハッシュを検査する。作業用の変数は以下の手順で共通。

```sh
root=$PWD
work=$(mktemp -d)
mkdir "$work/trainset"
python3 -m pip install numpy==2.3.5 Pillow==13.0.0
npm install
python3 hl/fixed.py --corpus corpus --output "$work/fixed"
python3 -B hl/fresh/prepare.py --repo . --out "$work/fresh"
(cd "$work/trainset" && python3 "$root/hl/training_set.py" --corpus "$root/corpus")
python3 -B hl/fresh/audit.py --corpus corpus --out "$work/fresh" \
    --fixed "$work/fixed" --trainset "$work/trainset"
```

学習用の注釈を手元から読む場合は `training_set.py` に `--person /path/to/person_keypoints_train2017.json` を追加する。ダウンロード先のファイルが変更された場合に勝手に画像を差し替える処理はない。JPEG 復号ライブラリの差でも RGB 検証が失敗する可能性がある。追加200枚の選択と監査の範囲は[別記](fresh/README.md)。

## 整数の学習を再実行する

```sh
g++ -O3 -march=native -fno-strict-aliasing -fPIC -shared -o "$work/hl.so" hl/mine.cpp
OPENBLAS_NUM_THREADS=1 python3 hl/train.py "$work/trainset" "$work/run" --lib "$work/hl.so"
sha256sum "$work/run/w2"
python3 hl/export.py "$work/run/w2" > "$work/model.h"
cmp "$work/model.h" hl/model.h
python3 -B hl/check_dev.py "$work/trainset"
```

照合用の w2 は左右展開済みの2,048バイト。SHA-256 は `f2ede7746fc5adbfb94faa05a0e6e693ce226f47f2f49d98152d2cb04bc04b16`。学習を初期化してから誤検出を2回収集し、左右対称にして1,024バイトを出力する。学習時の候補選択、スコア計算、SVM 更新、量子化は整数。写真の復号、COCO の小数座標の読み込み、IoU や F1 の事後集計、経過時間の表示は推論の外にある。比較対象の v26.2 を学習にも候補作成にも使わない。

## 同じ写真で比較する

```sh
bash hl/replay.sh "$work/fixed" "$work/fresh" "$work/results"
python3 -B hl/details.py "$work/results" "$work/report"
cat "$work/report/errors.json"
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["results"])' "$work/results/pool.json"
```

- 各回、新しい出力先を使う。CPU番号はこの環境の0〜7に合わせている。計測は共有環境で実施した。写真の対測定の一部では CPU 8 に固定した学習再現テストが同時に動いており、メモリ帯域などの影響は排除できない。
- [同期実行](baseline.cjs)では v26.2 の重みと JS を SHA-256 で照合し、標準設定の CPU 版で1枚ずつ検出する。独立した4プロセスが写真を分担し、各プロセスで先頭画像1枚をウォームアップする。[比較](compare.cjs)では新方式も同じ分担で実行し、写真ごとに JPEG と RGBA の SHA-256 の一致を検査する。固定500枚の v26.2 の検出集計が既存の数値と一致しなければ停止する。
- [写真処理の比較](parallel.cjs)では v26.2 に本番用の [photo-pool.cjs](../photo-pool.cjs) を使う。1枚ずつ、同じ RGBA を2方式に渡し、先に走らせる方式を交互に入れ替える。ウォームアップ各1回の後、全700枚を各1回測定する。検出枠、得点、順番がそれぞれの同期測定の保存結果と厳密に一致するかも検査する。
- すべての計測でファイル読み込み、JPEG 復号、プロセス作成、ハッシュ、採点を除く。新方式は[パイプ](pipe.cjs)に書き始める直前から全出力の受信まで、現行版は検出 API の呼び出しから結果受け取りまで。倍率は同じ集合での所要時間の合計の比。ブラウザーや別のCPUでの倍率は未検証。
- [内訳](details.py)は元の予測を再照合する。per-image.csv の時間は同期測定のナノ秒。pool.json の rows は写真処理の対測定で、両者は別の計測。画像や分類を選別してから平均を取る処理はない。
