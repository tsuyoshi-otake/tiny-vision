# tiny-vision 5K v25.2 の写真と動画の検証

[デモ](https://tsuyoshi-otake.github.io/tiny-vision/)は写真、動画、カメラ、一時停止中のフレームでWebGPUを優先します。Web WorkerとWebGPUのAPIがあればスイッチをオンにし、最初の入力で利用できるGPUを確認します。APIがないときは最初からCPUで処理します。ソフトウェアアダプターと判明した場合や初期化・演算に失敗した場合は、自動でオフにして同じフレームをCPUで再処理します。オフにした後は、画像や再生状態を切り替えてもオフを維持します。

## 実装

[写真の処理](runtime.js)は縮尺、画面端の反射、拡大、横方向の縮小、遠景の追加走査などをCPUとWebGPUで共有します。[WebGPU側](person/video-gpu.js)は勾配と方向別ヒストグラムの計算、正規化、畳み込みと活性化を担当します。追加検出A・Bは最初の2層を共有し、Aと基本検出器は3層目まで共有します。写真の複数の縮尺は合計65,536セルを目安に分割し、それを超える単独の縮尺は個別に処理します。枠の計算と選別、追跡はCPUで行います。

[再表示](demo/still.js)のため、同じ写真の基本検出、標準、遠景・混雑優先、再確認なしの各結果を別々に保持します。しきい値だけを変えたときは必要な範囲が揃っていれば再計算を省きます。実行方式を手動で変えたときは再検出します。デモの動画は混雑時の追加検出を有効にした標準設定に統一しました。

重みと判定設定は[従来と同じ4,805 B](README.md#重みと判定設定の内訳)です。v25.2のJavaScriptは98,019 Bです。実行コードとGPU上の作業メモリは重みの容量に含めていません。

## 検証結果

Chromium 156とSwiftShaderを使用しました。WebGPUへのコマンド送信を記録し、同じ入力から得たCPUとWebGPUの枠を1対1に対応付けました。スコアの下限は0.70です。

| 入力 | CPUの枠 | WebGPUの枠 | IoU 0.99以上で対応 |
|---|---:|---:|---:|
| [デモの写真3枚、標準](results/webgpu25.2-photos.json) | 41 | 41 | 41 |
| [駅前の写真、512×341、4設定の延べ数](results/webgpu25.2-modes.json) | 67 | 67 | 67 |
| [渋谷の動画21フレーム、512×288](results/webgpu25.2-video.json) | 162 | 162 | 162 |

写真の標準設定ではスタバ前11枠、駅前19枠、雨の交差点11枠です。3枚での座標・幅・高さの最大差は0.0076画素未満、得点の最大差は0.0118未満でした。浮動小数点演算の違いで、しきい値に近い候補の採否が変わる場合があります。表は実装の一致度を示します。実機GPUの速度は未測定です。記録したSwiftShaderの時間はソフトウェアで実行した値です。

固定200枚のCPU推論ではv24と検出結果が全件一致し、794人中388人を検出、誤検出128件、F1は59.24%でした。写真の準備と採点条件は[v25の検証手順](REPLAY25.md)に記載しています。固定200枚に対するWebGPUのF1は未測定です。

## 再現手順

Node.js 24、FFmpeg、Python 3、Playwright、Chromiumを使用します。比較用の画像とコードはループバックで配信します。実機のWebGPUが利用できる場合は、ブラウザー試験で `--swiftshader` を外します。

~~~sh
npm install
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v25.2-frozen.sha256
python -B bench/webgpu.py --swiftshader --photos --repeat 1
python -B bench/webgpu.py --swiftshader --photos --photo-key station --max-edge 512 --photo-mode all --repeat 1
python -B bench/webgpu.py --swiftshader --frames annotated --repeat 1
~~~
