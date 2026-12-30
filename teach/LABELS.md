# tiny-vision v2 人物の教師ラベル

公開の人物注釈と、オフラインで実行したセグメンテーションモデルの出力から、5,734例の人物に対する枠とマスクを作成した。元写真、動画、教師モデルの重みは含まない。この件数は画像上の人物例であり、同じ人の別写真や別の動画に映る同一人物を識別・除外していない。手作業で全輪郭を確認したデータでもない。姿勢や写り方の条件から、立位で遮蔽の少ない人物に偏る。誤った輪郭、隣の人の一部、持ち物が入る場合がある。

| 区分 | 入力 | 採用例 | v2での用途 |
|---|---:|---:|---|
| COCO 2017 | 1,044枚 | 4,331 | 検出とマスクの学習 |
| MOT17・MOT20 | 9動画の531フレーム | 1,403 | 検出の学習。マスクは候補の選別と閲覧用 |

## 読み出し

標準のPython 3とNumPyで `python read_data.py` を実行。サンプルは以下のとおり。

```python
from read_data import read
rows, masks = read('coco')
print(rows[0], masks.shape)  # (4331, 64, 32)
from PIL import Image
Image.fromarray(masks[0] * 255).save('mask0.png')
```

- `coco.csv` と `mot.csv` の `row` は対応する `.bits` 内の0始まりの序数。1例は256バイト、左上から右へ32画素、上から下へ64行、各バイトの最上位ビットが先。1が対象、0が背景。0番は0〜255バイト、1番は256〜511バイト。
- `image` は写真なら12桁のCOCO画像ID。動画は「シーケンス名-フレーム番号」で末尾のみを分離する。たとえば `MOT17-02-7` は公式プレビュー動画 `MOT17-02-raw.webm` を先頭から数えた0始まりの7番。配布注釈のフレーム番号はこれに1を足す。`instance` はCOCOの注釈IDまたは当該シーケンスの追跡ID。
- `x, y, w, h` は公開の人物枠から得た左上、幅、高さ。単位は元写真またはデコードしたプレビュー動画上の画素。MOTは1始まりの左上を補正し、解像度を変換済み。マスクはこの枠の中心を通り、縦幅を維持し横幅を高さの半分にそろえた範囲に対応する。0始まりの列 j、行 i の画素は `floor(x+w/2+(j+0.5-16)*h/64)` と `floor(y+(i+0.5)*h/64)` の座標を画像内に制限して取得した。正規化幅からはみ出た腕などは入らない。
- `conf` は教師モデルの人物スコアの平均、`box_iou` は教師の枠と公開枠とのIoUの平均。`flip_iou` は元の向きと反転を元に戻した推定マスクのIoU。`polygon_iou` は輪郭補正前の推定とCOCOの公開ポリゴンのIoUで、MOTは空欄。どの値も採用時の参考情報。独立した正解率ではない。
- `split.csv` はCOCOの初期1,224枚の分割と立位候補数。先行評価は test、調整は dev、学習候補は train。`manifest.csv` は同じ1,224枚、`extra.csv` は別の最終評価150枚の取得元とハッシュ。`source.json` はCOCO出典とライセンス番号表。`hashes.txt` は動画・元注釈ZIP・教師モデルのSHA-256。`teacher-audit.txt` は採用後の集計。

## 処理

枠を中心に切り出し、通常と左右反転の2回、教師モデルを実行した。反転IoUが0.65以上、人物スコアが平均0.37以上、公開枠とのIoUが平均0.57以上の候補を残した。COCOではマスクと公開ポリゴンのIoUが0.52以上なら、反転前後の平均ロジットに公開輪郭の内側で1.35加算し、外側で1.35減算して二値化した。MOTは平均ロジットをそのまま二値化し、同じシーケンスの同じIDから1例だけを採用した。反転例や切り出し位置を変えた例は件数に足していない。その他の面積・姿勢フィルタなどは姉妹配布のSDK内の corpus と teach を参照。

## 出典と利用条件

- [COCO Consortium, 2017](https://cocodataset.org/) の[注釈の条件](https://cocodataset.org/dataset/termsofuse.htm)に基づく。COCO由来の注釈を抽出、正規化、教師出力と合成した。COCO由来ラベルは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。元写真の権利・利用条件は各画像に従う。
- [MOTChallenge MOT17](https://motchallenge.net/data/MOT17/) と [MOT20](https://motchallenge.net/data/MOT20/) の訓練用データから枠を抽出、解像度を変換、マスクを推定した。MOT由来のラベル（mot.csv、mot.bits、デモに含まれる同じマスク）は [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) で提供。非営利・表示・継承の条件に留意すること。
- 教師に [University of León の YOLOv8n-seg ONNX 版](https://huggingface.co/unileon-robotics/YOLO8-ONNX/blob/main/yolov8n-seg.onnx) を使用。教師モデルのファイルは配布物に含まない。各データ提供元がこの派生データを評価・承認したものではない。
