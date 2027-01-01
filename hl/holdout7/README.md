# 第7回の追加評価用写真200枚

COCO val2017 から、過去の使用記録と重ならない200枚を推論前に固定した。[第6回](../holdout6/README.md)と同じ割合で、人物あり150枚と人物注釈なし50枚を選んだ。写真自体は第6回と異なるため、方式間の差は今回の同じ200枚で比較する。

| 区分 | 候補の写真数 | 採用枚数 | 正解人数 | 無視枠 |
|---|---:|---:|---:|---:|
| 人物あり `people` | 1,293 | 150 | 321 | 148 |
| 人物注釈なし `background` | 2,257 | 50 | 0 | 0 |
| 無視枠のみ | 135 | 0 | 0 | 0 |

正解が1人の写真は84枚、2人以上の写真は66枚。正解321人のうち、[従来の属性判定](../fresh/selection.py)では小さい人が117人、近い人が69人、座位が17人、立位が0人だった。属性は重複する。立位判定には体の比率や関節の注釈が必要で、実際に立っている人がすべて該当するとは限らない。

`background` の50枚には人物の注釈が1件もない。元データの注釈漏れはあり得る。この群では再現率を定義できないため、誤検出件数と、誤検出が生じた写真の枚数を確認する。200枚全体の集計には背景での誤検出も含める。

## 選定手順

1. COCO val2017 の5,000枚から、過去の公開台帳40件、固定評価、学習・開発、第1〜6回の追加評価に記録された COCO 画像 ID と Flickr 写真 ID を除く。ライセンスや姿勢による追加の絞り込みは行わない。
2. 人物のうち、群衆を除く高さ32画素以上の枠を正解とする。群衆または高さ32画素未満の枠は無視する。正解がある写真と人物注釈がない写真を別々に並べ、無視枠しかない写真は対象から外す。
3. `tiny-vision-hl7-val2017-v1/` の後にゼロ埋めしない十進画像 ID を続け、その文字列の SHA-256 昇順で各群を並べる。人物ありの先頭150枚と人物注釈なしの先頭50枚を順に連結し、[画像 ID 一覧](ids.txt)と[正解・無視枠](labels.json)を取得前に固定した。検出器の出力は選定に使用していない。

| 固定したファイル | SHA-256 |
|---|---|
| [ids.txt](ids.txt) | `d9aef84a8fffe4ef367c2164a3cde5e323c4b47c2919ed9cd07ca5412de29d6a` |
| [labels.json](labels.json) | `f9be634542cd16731bfce2b2424dcd183e2909232034e774d44a66084182f30d` |
| [fresh.csv](fresh.csv) | `63b87a206f1a2322b7dee7e3bda78374857610e84e64f0927d18d90eacf9d807` |

## 重複検査と再現

[監査記録](audit.json)には過去40台帳との照合に加え、固定500枚、学習・開発1,800枚、第1〜6回の追加評価1,115枚、計3,415枚の JPEG と復号した RGB 画素の照合結果を記録した。COCO 画像 ID、Flickr 写真 ID、JPEG と復号画素の SHA-256 のいずれも一致はなかった。台帳にない利用履歴は確認できない。切り抜きや再圧縮などの類似画像は検査していない。

[第1回の写真の準備](../REPLAY.md)と[第6回までの再現手順](../holdout6/README.md)を終えてから、リポジトリのルートで次を実行する。第1回の `$work/fresh/keypoints.json` と既存の各写真群を再利用する。取得に失敗した場合も別の写真に差し替えず、同じコマンドで再開する。

```sh
python3 -B hl/holdout7/rebuild.py --first "$work/fresh" --second "$work/fresh2" \
  --third "$work/fresh3" --fourth "$work/fresh4" --fifth "$work/fresh5" \
  --sixth "$work/fresh6" --fixed "$work/fixed" --trainset "$work/trainset" \
  --out "$work/fresh7"
cmp "$work/fresh7/audit.json" hl/holdout7/audit.json
```

[COCO Consortium の人物注釈](https://cocodataset.org/#termsofuse)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）から人物枠を抽出し、属性を付加した。写真は非商用の研究用で JPEG は同梱しない。[出典台帳](fresh.csv)に写真ごとの COCO URL、Flickr URL、ライセンス番号、群を記録している。写真のライセンスは CC BY-NC-SA 2.0 が57枚、CC BY-NC 2.0 が32枚、CC BY-NC-ND 2.0 が58枚、CC BY 2.0 が28枚、CC BY-SA 2.0 が16枚、CC BY-ND 2.0 が9枚。
