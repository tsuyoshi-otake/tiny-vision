# 人物注釈ゼロの対照群

COCO Consortium の person_keypoints_train2017.json の人物注釈262,465件すべてを対象とした。立位条件を満たさない人物や群衆の枠も含め、人物注釈が1件でもあれば画像単位で除外した。既存の8区分と先読み分を合わせた4,790画像も除外した。ライセンス番号4、5、7、8を満たす14,323枚から、文字列 `tiny-vision-v5-no-person-annotations-v1/` の後ろに10進数表記の画像IDを付けたもののSHA-256で昇順に並べ、先頭100枚を固定した。人間の目視や分類器の予測による選別はない。

画像内に人物が存在しないことを保証するデータではない。小さな人や人物のイラスト、写真、注釈漏れが含まれる可能性がある。人物を1件以上検出した画像の割合や画像100枚あたりの出力枠数は参考指標とし、人物ありのF1集計とは分ける。

各画像は個別の権利者の利用条件に従う。empty5.csvに元画像URLとライセンス番号、画像ID、JPEGのSHA-256を収録。COCOの[人物注釈](https://cocodataset.org/dataset/termsofuse.htm)はCC BY 4.0 で、画像ごとの人物注釈の有無を集計し、注釈ゼロの画像のみを抽出した。元写真は配布資料に含めていない。

READMEに記載の先行処理が完了した環境で実行する。

```sh
export PEOPLE_ROOT=/tmp/peopledata
PYTHONPATH=/path/to/v4/corpus python -B empty5.py
```

empty5.jsonの gt、ignore はすべて空配列。正解マスクを積み重ねるコードでは空配列を別扱いにすること。
