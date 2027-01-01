# 第3回専用の追加評価200枚

COCO val2017 から[第1回](../fresh/README.md)と[第2回](../holdout2/README.md)の追加評価に使わなかった200枚を固定した。対象は正解858人、無視枠205件。立位の人物を1人以上含む写真が対象で、人物のいない場面や座位だけの場面は含まれない。

## 選び方

[第1回の立位判定](../fresh/selection.py)を満たす人の輪郭ポリゴンがあり、ライセンス番号が1、2、3、6の写真は816枚ある。`tiny-vision-v8-val-v1/` にゼロ埋めなしの十進画像 ID を続けた文字列の SHA-256 昇順に並べ、1〜101番を第1回、102〜301番を第2回で使用した。今回は検出前に **302〜501番** の200枚を採用した。重複による差し替えはなかった。

[画像 ID 一覧](ids.txt)の SHA-256 は `c9ebda0f3cc59db5ee000618e2f53bc9e2f3f48805541f3a971dd90e99fc5394`。[正解枠](labels.json)には、立位に限らず群衆を除く高さ32画素以上の人物をすべて収録した。属性フラグと無視枠は第1回と同じ定義。

## 重複検査と再現

[過去40台帳の照合](audit.json)では画像 ID、Flickr 写真 ID、JPEG と復号画素の SHA-256 に記録がある範囲で一致なし。固定500枚、以前の追加評価400枚、学習・開発1,800枚は全件 JPEG を読み、復号画素でも重複がないことを検査した。古い台帳が記録していない画素や非公開の利用履歴は検査できない。再圧縮・切り抜きなどによる類似写真の検出は行っていない。

[写真の準備](../REPLAY.md)と[第2回追加群の再現](../holdout2/README.md)を終えてから、リポジトリのルートで実行する。第1回の `$work/fresh/keypoints.json` と画像群を再利用する。取得失敗や照合不一致で画像を差し替える処理はない。

```sh
python3 -B hl/holdout3/rebuild.py --first "$work/fresh" --second "$work/fresh2" \
  --fixed "$work/fixed" --trainset "$work/trainset" --out "$work/fresh3"
cmp "$work/fresh3/audit.json" hl/holdout3/audit.json
```

[COCO Consortium の人物注釈](https://cocodataset.org/#termsofuse)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）を選別し、正解枠と属性に変換した。写真は非商用の研究に使い、JPEG は同梱しない。ライセンスは CC BY-NC-SA 2.0 が81枚、CC BY-NC 2.0 が33枚、CC BY-NC-ND 2.0 が72枚、CC BY-ND 2.0 が14枚。[出典台帳](fresh.csv)に各写真の COCO URL と Flickr URL を記録した。
