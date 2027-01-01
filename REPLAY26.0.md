# tiny-vision 5K v26.0 の検証

[PR #8](https://github.com/tsuyoshi-otake/tiny-vision/pull/8) で試した[第2回の併用版](train/tail27/README.md)を標準の写真検出に採用した。実験名は mix、ファイル識別子は T27M。第2回で新しい畳み込みを学習した tail や、第7〜9回の整数オーバーフロー方式は使っていない。

## ビルドと検査

Node.js 24.24.0、sharp 0.35.6、Linux x86-64 で確認。リポジトリのルートで実行する。WASM は同梱済みで、Rust の再ビルドは不要。

```sh
npm install
npm run build
npm run pages
node eval/pages.cjs
npm test
sha256sum --check --quiet results/v26.0-frozen.sha256
cmp train/tail27/vision-mix.bin release/vision-5k-v26.bin
node cli.cjs samples/qfront.webp
node cli.cjs --v25 samples/qfront.webp
```

- [ビルド](build.cjs)は基礎モデルを元の部品から再圧縮し、先頭4,805バイトとの一致を確認する。末尾195バイトを含む全体の SHA-256 が[第2回の評価記録](train/tail27/results/mix-combined.json)と一致しなければビルドを止める。モデルは単独で5,000バイト。
- [モデル検査](eval/bytes.cjs)は圧縮した49項目と追加の5項目を検査する。[配布物検査](eval/release.cjs)は単体HTMLと[ハッシュ台帳](results/v26.0-frozen.sha256)を照合する。README の容量表を再生成する場合はビルド後に `node model-bytes.cjs` を実行する。
- [回帰テスト](eval/test-mix26.cjs)では、実験版と新しい配布版の出力、デモの Worker 処理、同一フレームの再利用、しきい値変更、破損したモデル、動画・追跡、旧モデルの読込、SIMD の途中失敗からの再試行を検査する。スタバ前の写真では0.70未満で採用された枠も確認する。追加した枠の得点は照合順を表すため、出力にしきい値を再適用しない。
- [Pages 検査](eval/pages.cjs)は `public/index.html` の重みとコード、写真4枚、動画と再生リストの一致を検査する。Pages の配信元は `gh-pages` ブランチ。画像と動画は前版と共通で、今回の配信対象の変更は `index.html` のみ。

## 判定処理

配布版では[写真用の判定](person/mix26.js)を組み込み、検出器Bの最終畳み込みの出力をメモリ上で読み取る。最初の検出が空の場合は追加走査を省く。人がいれば4通りの条件で再走査し、既存の候補やBの追加出力と照合する。3人以上いれば既存のBで重なりの少ない候補を追加できる。各走査では追跡を進めず、最後の検出結果だけに追跡を適用する。

標準条件は CPU、`fast: false`、`extended: true`、`verify: true`、`threshold: 0.7`、`minHeight: 64`。標準の写真と一時停止中のフレームに適用する。動画再生・カメラ、WebGPU、既定値以外の条件での写真、`mix: false`、または旧4,805バイトを渡した場合は従来の処理を使う。

## 評価の出典

写真のF1は[評価時のモデル](train/tail27/vision-mix.bin)で記録した値。固定200枚は390 TP、124 FP、404 FN、F1 59.63%。追加300枚を合わせると945 TP、312 FP、1,047 FN、58.17%。対応付き95%区間は固定200枚で旧版との差が−0.187〜+1.014ポイント、合算500枚で+0.024〜+0.856ポイント。繰り返し比較したデータのため、別の画像での向上を保証する数値ではない。

[画像準備と再評価の手順](train/tail27/README.md)に従い、画像を準備した環境では次のコマンドで配布した重みを実験時の推論器に渡して再採点できる。

```sh
m=release/vision-5k-v26.bin
node train/tail27/eval.cjs --weights "$m" --split combined --images data --jobs 8
node train/tail27/eval.cjs --weights "$m" --split bgtest8 --images data/bgtest8 --jobs 8
```

[速度の記録](train/tail27/results/all-times.json)は第2回の実験コードで測った開発用10枚の値。新しい配布版のブラウザー上の速度は、端末のCPUや画像に依存する。デモでは「写真の精度を優先」のオン・オフを切り替えて「ms / 検出」を比較できる。「ms / 再表示」は再計算を省いた場合の時間を示す。

旧版の台帳を確認するときは [v25.3時点のソース](https://github.com/tsuyoshi-otake/tiny-vision/tree/6fa43a462548e676fe1b19919e0d2a261ae5d3b0) を使う。
