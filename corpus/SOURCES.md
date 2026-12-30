# COCO 2017 の人物候補

[COCO Consortium の人物キーポイント注釈](https://cocodataset.org/#download) の訓練用ファイルから、立位に近い人物を抽出した。1,224枚、5,925件の候補。写真と人物注釈のIDは重複せず、JPEGのSHA-256にも重複はなかった。同一人物の別写真や似た構図が含まれる可能性がある。5,925件は個人を識別して数えた人数でも、AIが新しく手で描いたマスクの件数でもない。ここから実際の教師データに採用した件数や保留分は学習側の集計を参照すること。

- 高さ75 px以上、幅と高さの比0.19〜0.70、人物の面積が外接枠の24.5〜95%で、群衆単位の注釈を除外。キーポイントの座標が7か所以上にあり、肩から足首までの縦幅が身長相当の枠高の52%を超え、肩・腰・足首が順に下に並ぶ条件を付けた。遮蔽で一部の点が見えない場合も、座標があれば対象に含む。
- 選んだ人物の高さの中央値は163.75 px。画像内に残った対象外の人物・群衆6,011件についても、背景と誤認して学習しないよう枠を ignore に保存した。
- 複数人で、かつ比較的大きな人物が写る場面を優先した選択のため、COCO全体の分布を代表しない。COCOの公式評価用画像はこの抽出に使っていない。
- `set.json` の各場面は `file` がJPEGパス、`id` がCOCO画像ID、`gt` が人物候補、`ignore` が残りの枠。枠は左上座標 x, y と幅 w、高さ h の実数。マスクの全ポリゴンは `polys` に格納し、頂点数が最も多い部分だけを `poly` にも収録する。keypoints はCOCOの17点で1点ごとに x, y, v の順。

## 再取得

Python 3.12、Pillow 13、curl を使用した。空の作業ディレクトリを PEOPLE_ROOT に指定し、このREADMEと同じ場所で実行する。注釈の元ファイル約239 MBを含め、合計約550 MBの空き領域を見込む。

```sh
export PEOPLE_ROOT=/tmp/peopledata
mkdir -p "$PEOPLE_ROOT"
curl -fL --retry 3 https://huggingface.co/datasets/merve/coco/resolve/main/annotations/person_keypoints_train2017.json -o "$PEOPLE_ROOT/person.json"
python split.py
python download.py --workers 8
python manifest.py
```

`split.py` が注釈ファイルのSHA-256を検証し、全人物のうち立位の候補が多い画像を残す。`order.py` が利用条件と被写体の大きさを考慮して決定的に並べる。`download.py` が取得する画像と順番を `manifest.csv` で固定し、画像サイズとハッシュを照合する。`manifest.py` が画像をすべてデコードし、重複と件数をもう一度検証する。既存の `set.json` はダウンロード完了時に更新される。

## 出典と利用条件

- [COCO Consortium](https://cocodataset.org/) の2017年版注釈を抽出し、座標形式・フィールドを変更した。[注釈の利用条件](https://cocodataset.org/dataset/termsofuse.htm) は [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用した[注釈ミラー](https://huggingface.co/datasets/merve/coco/blob/main/annotations/person_keypoints_train2017.json) のハッシュを source.json に保存した。
- 画像の利用条件は各権利者により異なる。manifest.csv にはCOCOの画像ID、各JPEGのハッシュ、件数、ライセンス番号、COCO URL、Flickrの元画像URLを収録した。COCO記載の区分では4番（CC BY 2.0）が880枚、5番（CC BY-SA 2.0）が294枚、7番（既知の著作権上の制約なし）が50枚。番号とリンクは source.json を参照。元画像は同梱していない。
