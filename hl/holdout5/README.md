# 第5回の追加評価115枚

[第1回](../fresh/README.md)、[第2回](../holdout2/README.md)、[第3回](../holdout3/README.md)、[第4回](../holdout4/README.md)の追加評価計800枚を除き、COCO val2017 で同じ立位条件を満たす残り115枚を評価前に固定した。正解523人、無視枠135件。どの写真にも立位の条件を満たす人がいるため、無人や座位だけの場面は含まれない。

## 選定と正解枠

[立位の条件](../fresh/selection.py)に該当する人の輪郭ポリゴンがあり、ライセンス番号が1、2、3、6の候補は816枚ある。`tiny-vision-v8-val-v1/` にゼロ埋めしない十進画像 ID を続けた文字列の SHA-256 昇順に並べた。1〜101番は第1回、102〜301番は第2回、302〜501番は第3回、502〜701番は第4回で使用した。今回は **702〜816番** の全件を採用した。重複による差し替えや別条件での補充はない。

ライセンス番号が4、5、7、8の残る299枚も固定評価の200枚と第1回の99枚で使用済みで、これで全1,115枚を使い切る。[画像 ID 一覧](ids.txt)の SHA-256 は `58b8aa53d70ecc2d9fa627171b091833dcbfd0613fd451a98d097bfb97cf0ab3`。[正解枠](labels.json)には立位に限らず、群衆を除き高さ32画素以上の全人物を収録した。属性フラグと無視枠の定義は第1回と同じ。

## 重複検査と再現

[照合の記録](audit.json)では過去40台帳の画像 ID、Flickr 写真 ID、JPEG と復号画素の SHA-256 のいずれも記録のある範囲で一致なし。固定500枚、以前の追加評価800枚、学習・開発1,800枚については全 JPEG を復号して画素でも比較した。古い台帳で未記録の画素や非公開の利用履歴は確認できない。再圧縮や切り抜きなどによる類似写真の検出は行っていない。

[写真の準備](../REPLAY.md)と[第2回](../holdout2/README.md)、[第3回](../holdout3/README.md)、[第4回](../holdout4/README.md)の追加群の再現を終えてから、リポジトリのルートで実行する。第1回の `$work/fresh/keypoints.json` と以前の写真群を再利用する。取得失敗や照合不一致で別の写真に変更する処理はない。

```sh
python3 -B hl/holdout5/rebuild.py --first "$work/fresh" --second "$work/fresh2" \
  --third "$work/fresh3" --fourth "$work/fresh4" --fixed "$work/fixed" \
  --trainset "$work/trainset" --out "$work/fresh5"
cmp "$work/fresh5/audit.json" hl/holdout5/audit.json
```

[COCO Consortium の人物注釈](https://cocodataset.org/#termsofuse)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）を選別し、枠と属性に変換した。写真は非商用の研究用で、JPEG は同梱しない。ライセンスは CC BY-NC-SA 2.0 が48枚、CC BY-NC 2.0 が21枚、CC BY-NC-ND 2.0 が34枚、CC BY-ND 2.0 が12枚。[出典台帳](fresh.csv)に各写真の COCO URL と Flickr URL を記録した。
