# 第2回専用の追加評価200枚

[前回の追加200枚](../fresh/README.md)を使った試行から独立して比較するため、検出器の出力を見る前に COCO val2017 の画像 ID と正解枠を固定し、重複を検査した。対象は200枚、正解973人、無視枠224件。少なくとも1人が立位条件を満たす写真に限っており、人物のいない場面や座っている人だけの写真は含まれない。

## 選定

- [前回と同じ方法](../fresh/selection.py)で COCO val2017 を絞り込む。立位条件を満たす人にポリゴンがあり、ライセンス番号が1、2、3、6の写真は816枚ある。
- `tiny-vision-v8-val-v1/` の後にゼロ埋めしない画像 ID を十進表記で付け、SHA-256 の昇順で並べる。1〜101番は前回の追加評価で使ったため、続く102〜301番を全件採用した。重複による差し替えはなかった。[画像 ID 一覧](ids.txt)の SHA-256 は `ad4ec7d9f195419c194121da7fc216a0e6439b4806c84ddba62374be61b9a47f`。
- [採点用の枠](labels.json)は立位だけに絞らず、群衆を除く高さ32画素以上の人物をすべて数える。属性フラグと無視枠は前回と同じ定義。

## 重複検査と再現

[検査の記録](audit.json)では、過去の40台帳に掲載された画像 ID、Flickr 写真 ID、JPEG と RGB の SHA-256 に一致なし。固定500枚、前回の追加200枚、学習・開発1,800枚は全件 JPEG を復号して画素も照合し、一致はなかった。古い台帳で未記録の画素や非公開の利用履歴は確認できない。再圧縮や切り抜きによる類似写真の検出は行っていない。

[写真を用意する手順](../REPLAY.md)の後にリポジトリのルートから実行する。前回取得した `$work/fresh/keypoints.json` と画像群を再利用する。ファイルの照合に失敗した場合は停止し、別の画像には変更しない。

```sh
python3 -B hl/holdout2/rebuild.py --previous "$work/fresh" \
  --fixed "$work/fixed" --trainset "$work/trainset" --out "$work/fresh2"
```

[COCO Consortium の人物注釈](https://cocodataset.org/#termsofuse)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）から画像の選択、枠と属性の変換を行った。写真は非商用の研究に用い、JPEG は同梱しない。ライセンスは CC BY-NC-SA 2.0 が74枚、CC BY-NC 2.0 が38枚、CC BY-NC-ND 2.0 が78枚、CC BY-ND 2.0 が10枚。[出典台帳](fresh.csv)に COCO URL と Flickr URL を画像ごとに記録した。
