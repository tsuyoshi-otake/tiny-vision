# v9 の未使用写真を確定する

人物検出器の出力は、写真を選ぶときにも検査するときにも読みません。COCO train2017 の人物キーポイント注釈から、v4 と同じ `split.valid` の条件で立位に近い人物を選びます。v6 で決めた順序の続きを取り、v8 までの写真を再利用しません。人物ありはライセンス ID 4、5、7、8 の候補を使います。人物注釈のない対照群は別集計です。

| 区分 | 順序を決める SHA-256 の入力 | v9 の順位（1始まり） | 採用枚数 |
|---|---|---:|---:|
| 人物あり | `tiny-vision-v6-positive-v1/` と十進画像 ID を連結 | 1,652〜1,951 | 300 |
| 人物注釈なし | `tiny-vision-v6-background-v1/` と十進画像 ID を連結 | 1,731〜1,880 | 150 |

v8 の人物あり区分は1,534番の JPEG が既存ファイルと重なったため、1,651番まで消費済みです。今回の開始位置はその直後です。順位は画像の難しさ、人物数、推論結果を見て変えません。取得失敗時は同じ順位で再試行します。重複だけを除き、必要なら続く順位で補います。

## 再現

v8 までの学習・調整・確認用写真と `train8nc` を準備済みの状態で、SDK のルートから実行します。`PEOPLE_ROOT` の既定値は `/tmp/peopledata`。必要なものは Python 3.12、Pillow と取得時のネットワーク接続です。

```sh
python -B corpus/check8.py --fetch --workers 8
python -B corpus/val8.py
python -B corpus/check9.py --fetch --workers 8
python -B corpus/check9.py --verify --workers 4
```

`check9.py` は同梱の `check8.py` から旧区分の順位生成と JPEG の照合処理を呼び出します。過去14,070枚には、v8 までの13,870枚と YOLO11 比較用の val2017 の200枚が含まれます。画像 ID、対象の注釈 ID、Flickr 写真 ID、JPEG の SHA-256、画像の幅と高さを先頭に付けた復号 RGB の SHA-256 を照合します。過去に先読みした未採用の16枚も対象です。この16枚の元画像が手元にない場合も `prefetched9.csv` の記録で除外できます。

`check9.csv`、`bgtest9.csv` は予定順の台帳、`excluded9.csv` は重複の記録です。JPEG と評価用 JSON は `PEOPLE_ROOT` に作成します。既存台帳との不一致があれば処理を止めます。`--verify` は読み取り専用で外部に接続しません。
