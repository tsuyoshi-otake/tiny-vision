# YOLO11n-seg の比較手順

v8 のルートで実行する。Python 3、NumPy、OpenCV、ONNX Runtime の CPU 版を使う。検証環境の版は順に Python 3.12、NumPy 2.3.5、OpenCV 4.12.0、ONNX Runtime 1.23.2。モデルは[配布元のONNX](https://huggingface.co/unileon-robotics/YOLO11-ONNX/blob/main/yolo11n-seg.onnx)を使用。ファイルのメタデータはUltralytics 8.4.174、COCO学習、AGPL-3.0。SDKには同梱していない。写真、ONNXの取得と実行順は [REPLAY.md 第6節](../REPLAY.md) に記載。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B bench/yolo11.py
python -B bench/yolo11.py --timing
~~~

- `--model` は `/tmp/t8/yolo/yolo11n-seg.onnx`。この書き出しの SHA-256 は `f2616a376c3999dfecad4e1e4488c7a2729edf1c74081e74fdc9bdff4a1d6547`。ファイル全体は11,721,598バイト。グラフの初期化テンソル219個のデータ部分は11,600,904バイトで、学習以外の定数も含む。
- `--eval-dir` は標準で `/tmp/teach/eval`。その中の `val8.json` を画像順の配列として読み、各行の `key, width, height, gt, ignore` を使う。正解マスクは `{key}.raw` 先頭の幅×高さバイトで、255の画素は集計から外す。
- `--rgba-dir` は `/tmp/t8/rgba`。各画像は `{key}.rgba` に左上から行順で格納した8ビット RGBA。
- 既定の出力先は `--output` で変更できる。

## 推論と集計

RGB の縦横比を保って640×480に収め、余白を114で埋める。クラス80種のうち人物のスコアが最大かつ0.25以上の枠に対して、スコア順に IoU が0.70を超える重複枠を取り除く。小さい人物や座っている人物も、推論時の除外条件には使わない。

枠を元画像の座標へ戻す。各枠の32係数と32枚のマスク原型からロジットを計算し、元画像の画素中心を原型の座標に写して双線形補間する。枠内で値が正の画素を採用し、人物全員分の和集合を取る。この実装の補間・切り出し順は他の推論ライブラリと差が出ることがある。

`results/yolo11-val8.json` の `rows` は1画像ごとに `key, n, tp, fp, ignored, inter, union, boxes` を持つ。枠は `[左端, 上端, 幅, 高さ, スコア]`。正解との一致はスコア順、IoU 0.50以上で最大の未対応枠に1対1で割り当てる。一致せず対象外の人物と IoU 0.50以上の検出は `ignored` とする。画面全体のマスクにはこれらの検出も入る。`metrics` は合計件数、適合率、再現率、F1、全画像の `inter` 合計を `union` 合計で割った IoU を含む。正解の人物枠を与える評価は行わない。

`--timing` では先頭画像で3回の予備実行後、先頭30枚を1回ずつ測る。CPU 1スレッドで、RGBA からの前処理、推論、枠の選別、元画像への復元とマスクの統合を含む。セッション生成、ファイル読み込み、画像復号、正解との照合を除く。`results/yolo11-timing.json` の `rows` は `key, ms`、`metrics` に `images, warmup, mean_ms, median_ms, p95_ms` を保存する。両出力の `info` にモデル情報と実行条件を記録する。

## 計測範囲の違い

README の速度表には [times.csv](../results/times.csv) を使用した。`node bench/fullscreen.cjs` は v7、v8 とも人物別マスクを元画像の解像度に戻して画面全体の和集合を作る。計測後に30枚の検出枠と、正解との交差・和の画素数を評価時の記録と照合する。YOLO11 は同じく和集合まで計測した `--timing` の結果を使用し、`python bench/times.py` で画像順と時間を検算する。

[comparison.csv](../results/comparison.csv) の v8 の時間だけは、最初に計測したSDKの通常の戻り値までの時間。`node bench/speed.cjs` は人物別の32×64マスクが生成されたところで計測を止める。YOLO11との同一範囲での比較には times.csv を使う。時間の差には計測のばらつきも含まれる。
