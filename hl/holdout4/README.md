# 第4回の追加評価200枚

[第1回](../fresh/README.md)、[第2回](../holdout2/README.md)、[第3回](../holdout3/README.md)の合計600枚を除き、COCO val2017 から別の200枚を評価前に固定した。正解929人、無視枠169件。どの写真にも立位の条件を満たす人がいるため、無人の場面や座っている人だけの場面は含まれない。

## 選定と正解枠

[第1回の立位判定](../fresh/selection.py)に該当する人の輪郭ポリゴンがあり、ライセンス番号が1、2、3、6の候補は816枚ある。`tiny-vision-v8-val-v1/` にゼロ埋めなしの十進画像 ID を続けた文字列の SHA-256 を昇順に並べた。このうち1〜101番は第1回、102〜301番は第2回、302〜501番は第3回で使用した。今回は **502〜701番** の200枚を採用した。重複による差し替えはなかった。

[画像 ID 一覧](ids.txt)の SHA-256 は `72c702236088734f87edce1c8b08d57270fda37bcf4e40abf6085df165156f5b`。[正解枠](labels.json)には立位に限らず、群衆を除き高さ32画素以上の人物をすべて含めた。属性フラグと無視枠の定義は第1回と同じ。

## 重複検査と再現

[照合の記録](audit.json)では過去40台帳の画像 ID、Flickr 写真 ID、JPEG と復号画素の SHA-256 のいずれも記録のある範囲で一致なし。固定500枚、以前の追加評価600枚、学習・開発1,800枚については全 JPEG を復号して画素も照合した。古い台帳で未記録の画素や非公開の利用履歴は確認できない。再圧縮、切り抜きなどによる類似画像の検出は行っていない。

[写真の準備](../REPLAY.md)と[第2回](../holdout2/README.md)・[第3回](../holdout3/README.md)の追加群の再現を終えてから、リポジトリのルートで実行する。第1回の `$work/fresh/keypoints.json` と過去の画像群を再利用する。取得失敗や照合不一致で別の写真に変更する処理はない。

```sh
python3 -B hl/holdout4/rebuild.py --first "$work/fresh" --second "$work/fresh2" \
  --third "$work/fresh3" --fixed "$work/fixed" --trainset "$work/trainset" \
  --out "$work/fresh4"
cmp "$work/fresh4/audit.json" hl/holdout4/audit.json
```

[COCO Consortium の人物注釈](https://cocodataset.org/#termsofuse)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）を選別し、枠と属性に変換した。写真は非商用の研究に使い、JPEG は同梱しない。ライセンスは CC BY-NC-SA 2.0 が83枚、CC BY-NC 2.0 が38枚、CC BY-NC-ND 2.0 が68枚、CC BY-ND 2.0 が11枚。[出典台帳](fresh.csv)に各写真の COCO URL と Flickr URL を記録した。
