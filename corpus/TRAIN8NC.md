# v8 追加学習と独立確認の再現

## 資料の範囲

追加学習の写真は非商用研究用。データ源は [COCO Consortium の train2017](https://cocodataset.org/#download)。公式の検証・テストセットを使用していない。実際の写真はここに同梱せず、各出典URL、Flickrの元写真URL、ライセンス番号、JPEGのSHA-256、注釈件数を `train8nc.csv` に記載する。COCOの画像ごとのライセンス表で2は [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/)、1は [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) を指す。写真の権利者はそれぞれ異なる。ND付きの3と6および従来の4、5、7、8は今回の学習対象から除く。

[COCOの人物注釈](https://cocodataset.org/dataset/termsofuse.htm)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）は選別して座標形式を変換した。元の `person_keypoints_train2017.json` は [注釈ミラー](https://huggingface.co/datasets/merve/coco/blob/main/annotations/person_keypoints_train2017.json) と、隣接する `source.json` のSHA-256が一致するものを使用する。

## 採用数

| 写真の区分 | 写真数 | 対象注釈 | 対象外の枠 |
|---|---:|---:|---:|
| CC BY-NC 2.0 | 1,383 | 2,529 | 4,188 |
| CC BY-NC-SA 2.0 | 1,817 | 3,679 | 6,115 |
| 計 | 3,200 | 6,208 | 10,303 |

対象のうち、画像高の25%より背が低いか、枠の中心が上から40%より上にある人物は1,753件だった。JPEG合計は547,852,338バイト。候補の画像ID 446141 は過去に採用された画像ID 407259 とJPEGが完全一致したため除外し、次順位を補充した。採用した全画像の出典台帳 `train8nc.csv` のSHA-256は `65cfdf5be4670895271ac59566113d081cf7bf639b4e6b8880d7991882c24847`。

## 再現の前提

Python 3.12 と Pillow を使用する。v7 の corpus ディレクトリに同梱されたスクリプト・CSVと同じ場所に v8 のスクリプトとCSVを配置し、そこから実行する。別の場所に展開した場合は v7/corpus を PYTHONPATH に指定する。PEOPLE_ROOT に従来の人物・背景セット、`person.json`、`pool-long.json`、各区分のJSONとローカル写真があることを前提とする。データの置き場所を移した場合は従来の各JSONのファイル参照先も合わせる。学習の重みや推論コードは不要。

```sh
export PEOPLE_ROOT=/tmp/peopledata
python -B train8nc.py --fetch --workers 8
python -B train8nc.py --verify --workers 4
```

1行目のPythonコマンドで固定順に取得し、`$PEOPLE_ROOT/train8nc.json` と `$PEOPLE_ROOT/train8nc/` に保存する。2行目はネットワークに接続せず、全既存画像との照合をやり直し、順位、除外、全採用JPEG、全注釈、CSV、JSONの一致を確認する。中断時には同じ取得コマンドを再実行できる。およそ620 MBの追加空き容量を見込む。

## 写真の選定と監査

1. 過去の10,220枚を使うのは重複排除のためだけ。未使用の先読み16枚のJPEGが従来の再現時に残っていない場合、画像IDとFlickrのIDで除外し、実際にハッシュ照合した枚数を出力する。v7でJPEGまたはRGBの重複が確認された3件も既存の除外CSVで除く。将来用の立位候補693枚は画像を取得せず、ライセンス番号とCOCO画像ID、Flickr写真IDで除外する。
2. v4から共通の `split.valid` を使い、立位に近い人物を1件以上含む写真を選ぶ。外接枠の高さ75px以上、幅高比0.19〜0.70、枠面積に対するマスク面積比0.245〜0.95、群衆枠以外でキーポイント座標が7点以上あり、肩・腰・足首が所定の上下関係を満たすことが条件。対象は `gt`、対象外の人物と群衆の枠は `ignore` とし、マスクには `polys` の和集合を使う。数えるのは写真内の人物注釈で、人物を識別した実人数ではない。
3. ライセンス番号2の残り1,384枚を先に、次に番号1の7,350枚を候補にする。同じライセンス内は文字列 `tiny-vision-v8-nc-v1/` と先頭ゼロなしの10進画像IDを連結した文字列のSHA-256昇順とした。人物の大きさ、位置、人数、モデルの得点で順位は変えない。
4. 順序に従って、過去および新規採用分とCOCOの画像ID、Flickrの写真ID、対象人物注釈ID、JPEGと寸法付きデコードRGBのSHA-256を比較する。JPEG、RGB、Flickrの完全一致は除外し、同順位表の次の写真で補充する。除外記録は `excluded8nc.csv` に残す。取得失敗・寸法相違・既存資料との不整合は停止して確認する。重複照合で、異なる瞬間や視点から撮られた似た場面までは除外できない。

## 独立確認用の計画

`check8.py` は学習データの準備時に実行しない。v6・v7の固定順位表を保持し、立位のある `check8` には次の1,351〜1,650位の300枚、人物注釈ゼロの `bgtest8` には次の1,581〜1,730位の150枚を予定する。順位は1始まり。過去のプレフィックスとv8追加学習のCSVハッシュを検証し、過去の全区分、追加学習分、2つの独立確認区分の相互間で重複を照合する。JPEG、RGB、Flickr写真IDの一致が見つかった場合は同じ区分の次順位によって補う。注釈ゼロの写真でも人が小さく写っている可能性があり、対照群は人物F1とは分けて集計する。

独立確認データを取得するときだけ次のコマンドを使う。取得後は `--verify` でオフライン照合できる。実行時には `check8.csv`、`bgtest8.csv`、`excluded8.csv` と、PEOPLE_ROOT に同名区分の画像ディレクトリとJSONを生成する。

```sh
python -B check8.py --fetch --workers 8
python -B check8.py --verify --workers 4
```

## 比較用 val2017 写真との照合

別途 `val8.py` で固定された200枚がローカルにある場合は、同じディレクトリから `python -B verify_val.py` を実行する。v8の独立確認データも準備済みのときは `python -B verify_val.py --full` を使う。どちらも画像・注釈の一致と重複だけを点検し、追加取得、推論、モデル出力の読み込みは行わない。既存データの検査結果をこの環境内で再利用する場合は、先に `python -B index8.py` を実行してから、照合コマンドに `--cache old.json.tmp` を加える。別環境での再現にはキャッシュを使わず、すべての画像のハッシュを計算し直す。
