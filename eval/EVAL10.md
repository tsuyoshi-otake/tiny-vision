# v9 と v10 の人物検出を同じ写真で比べる

主評価は [check10 の 85 枚](../corpus/CHECK10.md)です。人物注釈のない 150 枚は検出が出た写真数と総枠数を集計します。別のライセンス集合で抽出した [補足評価 500 枚](../corpus/SUPPLEMENT10.md)は独立に採点します。開発用の heldDev10 は採点対象に含めません。

Node.js 24 と指定の sharp を使い、リポジトリのルートで実行します。両区分を固定した後に各写真を処理し、両区分の処理を終えてから集計します。

```bash
set -eu
python -B corpus/check10.py --verify --background
python -B corpus/supplement10.py --verify
node --test eval/test10.cjs
models=(--models release/tiny-vision-3k-v9.js release/vision-3k-v9.bin
                 release/tiny-vision-3k-v10.js release/vision-3k-v10.bin)
primary=("${models[@]}" --out results/eval10/primary)
supplement=("${models[@]}" --supplementary --out results/eval10/supplementary)
node eval/run10.cjs "${primary[@]}" --freeze
node eval/run10.cjs "${supplement[@]}" --freeze
node --expose-gc eval/run10.cjs "${primary[@]}"
node --expose-gc eval/run10.cjs "${supplement[@]}"
node eval/run10.cjs "${primary[@]}" --aggregate
node eval/run10.cjs "${supplement[@]}" --aggregate
node eval/run10.cjs "${primary[@]}" --audit
node eval/run10.cjs "${supplement[@]}" --audit
```

中断時は同じコマンドで再開します。分割実行する場合は推論の行に `--part 0 --parts 3` のように指定し、0〜2 の各部分を実行します。結果の検証には各ディレクトリの `freeze.json`、`predictions.json.gz`、`summary.json` と双方のコード、重み、評価用の注釈 JSON を使います。`--audit` は画像の復号や再推論を省き、検出枠と注釈から採点を再現します。

v9 は配布版のコードと重みのハッシュを照合します。v10 は総量 3,070 バイト以下、末尾 772 バイトのマスク・車・顔画像用の重みが v9 と同一であることを確認します。二つのモデルに同じ画像を sRGB の RGBA 配列で渡し、各モデルの標準設定でマスク出力を無効にします。

採点は検出順に IoU 0.50 以上で未対応の正解枠と一対一に対応させ、未対応で除外枠との IoU が 0.50 以上の検出を除きます。区分内で件数を合算し、F1 を `2 TP / (2 TP + FP + FN)` で求めます。95% 区間は写真を単位に 10,000 回復元抽出するペア・ブートストラップで求めます。差は v10 から v9 を引いた値です。80% の目標は主評価の丸める前の F1 で判定します。

## 3,064 バイトの内訳と再構築

v9 の人物検出 2,265 B をそのまま使い、補正値 21 B と混雑時の設定 6 B を追加しました。人物検出は合計 2,292 B です。マスク 496 B、車検出 200 B、顔画像分類 76 B は v9 と同じです。追跡の重みは 0 B です。JavaScript、映像、作業メモリ、比較用の v9 はこのサイズに含めません。

v9 の候補枠のうち、スコア 1.50 以上、候補との IoU が 0.20 未満の別の枠が二つ以上あるかを調べます。そのうち一つ以上が、縦方向の中心の差が候補の高さの 0.50 倍未満で、高さの比の自然対数の絶対値が 0.60 未満なら、候補に 0.40 を加点します。加点後のスコアを別の候補の判定に使わないので、加点は連鎖しません。

下限を超えた幅が 0.45 未満の枠でだけマスクを計算し、最大 0.45 を減点します。横と縦の色勾配の比、縦方向に持続する輪郭、上端の中央と外側の人物らしさの差、上部の縦勾配の差、胴の中心の人物らしさ、2 行離れたエッジの相関、画像に対する枠の高さを使います。マスク表示を切っても、判定に必要な分は計算します。

Node.js 24 と npm、補正値の再学習には Python と NumPy を使います。配布した特徴量からの再学習に写真や外部モデルは必要ありません。

```bash
npm install --no-audit --no-fund
python -B train/fitRatio.py
npm run build:v10
sha256sum -c results/eval10/fixed.sha256
npm test
npm run pages:v10
node eval/pages.cjs
```

[train/ratio.csv](../train/ratio.csv) は開発用の候補 1,522 件の数値です。1 行はグループ番号、背景フラグ、正解ラベル、v9 スコアから 0.70 を引いた値、上記 7 特徴です。グループ 0 は dev4・dev・dev5・bgdev6、1 は check7・bgtest7、2 は check8・bgtest8 です。以前の評価写真を含むため、これらの写真は v10 の独立評価には使えません。

v9 が出したスコア −0.40 以上 2.20 以下の候補を対象に、上位から一対一対応を取り、除外枠にだけ重なる候補を省きました。背景サンプルの重みを 2 倍にして、L2 正則化付きロジスティック回帰を当てはめます。係数を v9 のスコア係数で割り、標準化を戻してから符号付き 8 ビット整数に丸めます。補正の強さと方向は開発用データで選びました。数値表の作成に使った画像は同梱していません。

## 採用しなかった案

候補の再採点器も 10,302 枚の 141,806 枠で再学習しました。輪郭の傾きを使わない 224 次元、中央部分に加える 248 次元、全体に加える 280 次元を比較しました。標準しきい値での F1 を示します。いずれもこの表で比較した後に不採用としました。

| 開発時の比較 | check9 の 300 枚 | heldDev10 の 500 枚 |
|---|---:|---:|
| v9 | 78.01% | 75.96% |
| 224 次元 | 76.42% | 75.49% |
| 248 次元 | 77.28% | 75.71% |
| 280 次元 | 76.96% | 75.46% |

マスクで加点と減点の両方を行う案は、check9 で 76.46%、heldDev10 で 75.72% でした。そこで減点の強さを半分にし、混雑時の加点を独立させました。開発用の人物写真 1,849 枚をまとめた F1 は 77.89% から 78.15% に、別の背景写真 630 枚に出た検出枠は 175 件から 150 件になりました。これらは設定選択後の参考値です。
