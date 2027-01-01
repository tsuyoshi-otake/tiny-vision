# 再現手順

Linux x86-64、AVX2、WebAssembly SIMD を使う。計測環境は AMD EPYC 9V74、Node.js 24.24.0、sharp 0.35.6、GCC 14.2.0、binutils 2.44、Python 3.12.16、NumPy 2.3.5、scikit-learn 1.8.0、Pillow 13.0.0。公開版の写真モードとの計測には CPU 0〜7 と taskset、flock を使う。作業はリポジトリのルートから始める。

## 1枚を試す

Git で取得した実行ファイルの権限を維持する。ZIP から展開した場合は `chmod +x hl/hybrid/propose hl/large/person` を実行する。入力は幅と高さが各1〜640画素の RGBA8。呼び出しは1インスタンスにつき順番に行い、最後に close する。出力は画素単位の左上座標と幅・高さ、順位付け用の得点、ラベル。得点は確率ではなく、負の値も返す。

```bash
set -euo pipefail
npm install
(cd hl/hybrid && sha256sum -c results/frozen.sha256)
python3 -B hl/hybrid/verify.py
node - example.jpg <<'JS'
const sharp=require('sharp')
const {createHybrid}=require('./hl/hybrid/hybrid.cjs')
async function main(){
  const {data,info}=await sharp(process.argv[2]).resize(640,640,{fit:'inside',withoutEnlargement:true})
    .toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const detector=createHybrid()
  try{
    console.log(await detector.run(data,info.width,info.height))
    console.log(detector.lastStats)
  }finally{await detector.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
JS
```

明示的に `createHybrid({mode:'local'})`、`coarse`、`hybrid`、`rescue` の各構成も選べる。既定は `rescue`。内部の SIMD カーネルの呼び出し順とメモリ配置が v26.2 に依存する。リリースを交換する際は下の再現テストを行う。

## 再ビルド、再学習、開発用の照合

[第1回の写真準備](../REPLAY.md)を実行し、同じシェルの `$work` に fixed、fresh、trainset を用意する。[第2回](../holdout2/README.md)、[第3回](../holdout3/README.md)、[第4回](../holdout4/README.md)、[第5回](../holdout5/README.md)の順に追加評価の写真を用意する。JPEG は同梱しない。帰属表示や利用条件は各台帳を参照する。

```bash
set -euo pipefail
python3 -m pip install scikit-learn==1.8.0
(
  cd hl/hybrid
  sh build.sh
  sha256sum -c results/frozen.sha256
  test "$(wc -c $(awk '{print $2}' results/frozen.sha256) | tail -1 | awk '{print $1}')" -le 500000
)
node hl/hybrid/check.cjs "$work/trainset" | cmp - hl/hybrid/results/development.json
node hl/hybrid/count.cjs "$work/trainset" | cmp - hl/hybrid/results/compute.json
bash hl/hybrid/retrain.sh "$work/trainset" "$work/hybrid-training"
```

[ビルド](build.sh)では [100 KB 版の学習済みモデル](../wide/model.bin)から先頭の判定木群と全辺の補正木を抜き出し、候補を広く残す条件でコンパイルする。使用する学習済みデータは33,280バイト。コンパイラやリンカーが違うとハッシュは変わり得る。[再学習](retrain.sh)は元の HL と CNN を固定し、候補を採用する判定と位置補正を学び直す。各モードで元画像と左右反転画像の特徴量を取り出し、作業用の別ディレクトリに再生成して配布版と比較する。BLAS や CPU の違いで浮動小数点の下位桁が変わり、ファイル比較に差が出ることがある。開発用の再推論では全4構成で TP、FP、FN、F1 の一致を検査し、異常寸法、二重実行、終了後の呼び出しも検査する。

## 同じ815枚で再評価

```bash
out="$work/exp5"
dest="$out/results"
mkdir -p "$dest"
args=("$work/fixed" "$work/fresh4" "$work/fresh5" "$out")
bash hl/hybrid/benchmark.sh "${args[@]}" prepare
node hl/hybrid/control.cjs "${args[@]}"
cp -R "$out/control" "$dest/"
bash hl/hybrid/benchmark.sh "${args[@]}" measure
cp "$out/bench/"{fixed,fresh,unseen}.json "$dest/"
python3 -B hl/hybrid/report.py "$out" "$dest"
bash hl/hybrid/ablate.sh "${args[@]}" "$dest"
taskset -c 0-7 node hl/hybrid/timing.cjs "${args[@]}" > "$dest/timing.json"
cmp "$dest/ablation.csv" hl/hybrid/results/ablation.csv
cmp "$dest/control/per-image.csv" hl/hybrid/results/control/per-image.csv
```

[準備・計測](benchmark.sh)では全写真で v26.2 の同期処理を照合する。固定500枚と前回の200枚の時間比較は、[第4回](../large/results/)に収録した同一画像・同一リリースの写真ワーカーの時間を再利用する。追加115枚は v26.2 の写真ワーカーとハイブリッドを各写真で交互に先行させ、同期版と写真ワーカーの枠が一致することも検証する。1プロセス当たり50枚、新規群は25枚で区切り、先頭の写真を各方式で1度ウォームアップする。起動、JPEG 復号と照合は時間から除く。プロセス間の RGBA 転送、HL、CNN、最終判定、結果の受信は含める。途中再開には同じディレクトリで同じコマンドを使う。

[再採点](report.py)は各検出結果と時間台帳、入力、推論ファイルのハッシュを検査する。F1 の差の95%区間は写真単位で同じ番号を両方式から復元抽出し、群ごとの写真数を固定して1万回集計する。[構成比較](ablate.py)では時間計測後に別途3構成を実行し、記録済みの既定版と[前回の HL 単体](control.cjs)に照合する。設定は選び直さない。再計測で時間と時間を含むファイルのハッシュは変わる。

[追加の処理時間測定](timing.cjs)では、上記で保存した local と hybrid の全枠に再度照合する。既存700枚では実行順を画像ごとに反転し、新規115枚では v26.2 も含めた3方式を巡回順で測る。この計測では同じ Node プロセスで規定の枚数ごとに検出器とワーカープールを作り直す。初回の既定版と追加計測の v26.2 の時間はそれぞれの測定回の値を使う。
