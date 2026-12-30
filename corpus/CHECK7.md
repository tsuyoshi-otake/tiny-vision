# v7 独立確認用の分割手順

分割手順は推論前に固定した。取得の記録は `audit7.log`、使用した画像の一覧は `check7.csv` と `bgtest7.csv` にある。

## 取得前に定める順番

- データ源、対象の立位条件、ライセンス番号4・5・7・8、SHA-256で決める順序は、従来の `check6.py` と同じ。COCOの公式評価セットとは異なる [COCO train2017](https://cocodataset.org/#download) の独自分割となる。
- v5までの既存4,890枚を先に除外する。注釈ファイルのSHA-256、v6時点の候補数、v6の全選択済み画像IDと順番を照合する。v7の追加学習用 `train7nc.csv` も確定したSHA-256と突き合わせる。
- `check7` は `split.valid` を満たす立位に近い人物が1人以上いる写真を対象とする。文字列 `tiny-vision-v6-positive-v1/` とゼロ埋めしない10進画像IDを連結し、SHA-256昇順に並べる。全2,043枚のうち学習・独立評価に使用した計1,050枚に続く1,051〜1,350位が最初の300枚となる。
- `bgtest7` は群衆枠やキーポイント未登録の人物を含めた全人物注釈262,465件に画像IDが一度も登場しない写真を使う。文字列 `tiny-vision-v6-background-v1/` と10進画像IDを使って同様に並べる。全14,223枚のうち学習、調整、独立確認に使用した計1,430枚に続く1,431〜1,580位が最初の150枚となる。注釈のない人物が写っている可能性はあり、人物ありのF1には混ぜず、対照群の検出件数と検出画像割合を別に集計する。

## 重複と不一致

v6までの既存7,370枚（うち未使用の先読み16枚）と非商用研究用の追加学習2,400枚を除外する。画像ID、Flickr写真ID、対象の注釈ID、JPEGのSHA-256、寸法とデコード後のRGB画素のSHA-256を照合する。クリーンなv6再現時に先読み16枚のJPEGが保存されなかった場合、その分は画像IDとFlickr写真IDのみで除外する。画素照合の実件数は実行時に出力する。

正例を先に固定し、対照群を次に固定する。JPEG、RGB画素またはFlickr写真IDが既存画像や先に採用した画像と一致した場合に限り、当該候補を外し、同じ区分の次順位を補う。重複したID、順番、照合理由は `excluded7.csv` に残す。画像の破損や取得失敗、出典や記録の不一致の場合は停止し、同じ順番で再実行する。得点や正解率による差し替えは行わない。

## 明示的に取得するときだけ実行

Python 3.12、Pillow、v6の `split.py`、`check6.py`、`download.py` を用いる。既存の全分割と `pool-long.json`、`person.json`、`train7nc.json` が PEOPLE_ROOT にあることを前提とする。引数なしでは取得しない。以下はスクリプトがあるディレクトリで実行する例。

```sh
export PEOPLE_ROOT=/tmp/peopledata
export PYTHONPATH=/path/to/v7/corpus
python -B check7.py --fetch --train-csv /path/to/train7nc.csv --workers 12
```

生成対象は PEOPLE_ROOT の `check7.json`、`check7/`、`bgtest7.json`、`bgtest7/` と、スクリプトの横に置く `check7.csv`、`bgtest7.csv`、`excluded7.csv`。採用CSVに画像ID、写真ごとのライセンス番号、COCO・Flickrの出典URL、JPEGのSHA-256と注釈件数を記録する。ダウンロード中のファイルと重複画像は区分別の非表示の一時ディレクトリ内に残り、評価用ディレクトリに含まれない。

オフラインの検証では取得済みのCSV、JSON、写真が必要となる。次の処理は追加取得や書き込みを行わず、同じ順位から各区分を再構成して照合する。

```sh
python -B check7.py --verify --train-csv /path/to/train7nc.csv
```
