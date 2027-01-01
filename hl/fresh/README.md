# 追加評価用 COCO val2017 の200枚

この実験では検出器を実行する前に、画像 ID と正解枠を固定した。過去の使用範囲は [tiny-vision の基準コミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/cbef269feb16aa9bfeb82e45b769aab4817f48f0) の公開台帳から確認した。非公開の実験や台帳に記録されなかった利用は確認できない。

## 選び方

1. COCO val2017 の人物キーポイント注釈を取得し、元の `corpus/val8.py` が指定した SHA-256 と照合する。`corpus/split.py` の立位条件を満たす人物が1人以上いて、対応するポリゴンを持つ1,115枚を選ぶ。
2. 元の val8 と同じく、`tiny-vision-v8-val-v1/` にゼロ埋めしない十進画像 ID を続けた文字列の SHA-256 昇順に並べる。ライセンス ID が4、5、7、8の299枚のうち先頭200枚は val8 と順序まで一致する。残りの99枚を採用した。
3. 立位条件と順位の決め方は同じまま、ライセンス ID が1、2、3、6の816枚から先頭101枚を加えた。既存と同じライセンス条件に限った結果は先頭99枚で確認できる。取得失敗や予測結果に応じた差し替えは行わない。
4. 採点用の正解は、立位に限らず群衆を除く高さ32画素以上の全人物とする。`results/pose11-boxes.json` と同様に、正解枠は `[x,y,w,h,flags]`、無視枠は `[x,y,w,h]`。フラグの下位ビットから順に small、near、seated、standing を表す。val8 の全200枚で正解枠・フラグ・無視枠・並び順が基準ファイルと一致することも検査する。

| 追加評価群 | 写真 | 正解人数 |
|---|---:|---:|
| 元のライセンス条件 | 99 | 453 |
| 追加ライセンス条件 | 101 | 462 |
| 合計 | 200 | 915 |

無視枠は計168件。立位の人物が含まれる写真に限定した比較で、人物のいない場面や座位だけの場面を代表しない。

## 再現と重複検査

Python 3、Pillow、curl を使用。復号した RGB の SHA-256 には JPEG デコーダーの違いが影響し得る。今回の環境は Pillow 13.0.0、libjpeg-turbo 3.2.0。基準コミットのフルチェックアウトを `repo` に、固定500枚を `data` に、今回の学習・開発用画像とラベルを `trainset/data`、`trainset/labels.json` に用意し、これらの親ディレクトリで実行する。

```sh
python -B repo/hl/fresh/prepare.py --repo repo --out fresh
python -B repo/hl/fresh/audit.py --corpus repo/corpus --out fresh --fixed data --trainset trainset
```

- `ids.txt` は評価前に固定した ID の順序。SHA-256 は `7f94392b0b5cd1163df9069bfbf7aba08012d05d9df2ebea5b8e95f666ee08a2`。
- `fresh.csv` は各 JPEG の出典、ライセンス番号、JPEG と復号画素のハッシュを記録する。RGB は画像サイズをビッグエンディアンの32ビット整数2個で先頭に付けた版と、付けない版を用意した。
- `audit.py` は過去の学習・開発・評価に加えて除外・先読み分も含む40台帳を照合する。画像 ID、Flickr 写真 ID、JPEG、RGB の記録がある欄すべてを検査する。古い台帳には RGB が未記録の写真もある。今回の学習・開発用1,800枚と固定500枚については全 JPEG を直接復号して照合する。画像をリサイズしたり再圧縮したりした類似写真の検出は対象外。

## 出典

[COCO Consortium](https://cocodataset.org/#download) の [人物注釈](https://cocodataset.org/#termsofuse)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）をフィルタリングし、枠と属性に変換した。[取得元の注釈ミラー](https://huggingface.co/datasets/merve/coco/blob/main/annotations/person_keypoints_val2017.json) を使用。写真の権利とライセンスは画像ごとに異なる。非商用の研究用として、JPEG は同梱しない。COCO ライセンス ID は1が CC BY-NC-SA、2が CC BY-NC、3が CC BY-NC-ND、4が CC BY、5が CC BY-SA、6が CC BY-ND（いずれも2.0）。各画像の COCO URL と Flickr URL は `fresh.csv` に記録した。
