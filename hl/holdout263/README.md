# v26.3 の追加確認用写真40枚

COCO val2017 の5,000枚から、[第7回](../holdout7/README.md)までの記録と重ならない写真を選んだ。人物あり30枚と人物注釈なし10枚の順に、画像 ID と正解枠を推論前に固定した。40枚の小規模な確認用標本なので、固定500枚の結果とは分けて扱う。

| 区分 | 候補 | 採用 | 正解人数 | 無視枠 |
|---|---:|---:|---:|---:|
| 人物あり `people` | 1,143 | 30 | 86 | 16 |
| 人物注釈なし `background` | 2,207 | 10 | 0 | 0 |
| 無視枠のみ | 135 | 0 | 0 | 0 |

正解が1人の写真は16枚、複数人の写真は14枚。正解86人のうち、[従来の属性判定](../fresh/selection.py)で小さい人は22人、近い人は19人、座位は5人、立位は0人だった。属性は重複し得る。立位判定には関節の記録や体の比率を使うため、実際に立っていても該当しない場合がある。

## 選び方と重複の検査

1. 過去の公開台帳40件、固定評価、学習・開発、第1〜7回の追加評価で記録された COCO 画像 ID と Flickr 写真 ID を除外する。
2. 群衆を除く高さ32画素以上の人物をすべて正解とし、群衆と32画素未満の枠を無視する。正解を含む写真と、人物注釈が1件もない写真を分ける。無視枠しかない写真は使わない。
3. `tiny-vision-hl263-val2017-v1/` にゼロ埋めしない十進画像 ID を続けた文字列の SHA-256 昇順に各群を並べる。人物ありの先頭30枚、背景の先頭10枚をこの順に連結する。検出器の出力による選別や、取得失敗による入れ替えは行っていない。

背景10枚の評価には、誤検出の件数と誤検出が発生した画像数が使える。人物注釈がない写真にも、元の注釈に見落としがある可能性は残る。

[監査記録](audit.json)には、過去の台帳との照合に加え、固定500枚、学習・開発1,800枚、過去の追加評価1,315枚の計3,615枚を復号した検査結果を記録した。COCO 画像 ID、Flickr 写真 ID、JPEG と復号画素の SHA-256 のいずれも、記録のある範囲で一致しなかった。記録のない利用履歴や、再圧縮・切り抜きなどの類似画像は検査対象外。

## 再現

[第7回までの写真の準備](../holdout7/README.md)を終えてから、リポジトリのルートで次を実行する。第1回の `$work/fresh/keypoints.json` と過去の各群の写真を再利用する。[復元スクリプト](rebuild.py)は画像 ID の選定をやり直し、以下の固定ファイルと照合する。写真は COCO の配布元から取得する。検出器の実行は不要。

```sh
python3 -B hl/holdout263/rebuild.py --first "$work/fresh" --second "$work/fresh2" \
  --third "$work/fresh3" --fourth "$work/fresh4" --fifth "$work/fresh5" \
  --sixth "$work/fresh6" --seventh "$work/fresh7" --fixed "$work/fixed" \
  --trainset "$work/trainset" --out "$work/fresh263"
cmp "$work/fresh263/audit.json" hl/holdout263/audit.json
```

| ファイル | SHA-256 |
|---|---|
| [画像 ID 一覧](ids.txt) | `486144ab1775f471c7d42837071f99e9cde887c39002d1545815ccc2b934bf8e` |
| [正解・無視枠](labels.json) | `ff82f2aa7ba51258f28a335db30b02d3943da02c534ba01d6b17e99fbdd1b294` |
| [出典台帳](fresh.csv) | `f852fb2f9bcab84f36abb9b1ca72089f0720f7e4b7697623bfcdbc29d497ddbd` |

[COCO Consortium の人物注釈](https://cocodataset.org/#termsofuse)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）を選別し、枠と属性に変換した。写真は非商用の研究に使用し、JPEG は同梱しない。写真のライセンスは CC BY-NC-SA 2.0 が12枚、CC BY-NC 2.0 が4枚、CC BY-NC-ND 2.0 が15枚、CC BY 2.0 が4枚、CC BY-SA 2.0 が3枚、CC BY-ND 2.0 が2枚。個別の COCO URL と Flickr URL は出典台帳に記載している。
