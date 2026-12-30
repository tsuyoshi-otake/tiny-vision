# 渋谷スクランブル交差点のデモ素材

Wikimedia Commons の公開素材を使っています。下表のライセンスはそれぞれの素材と、このディレクトリで配布する変換版に適用します。検出枠、マスク、一時IDはブラウザーが描画します。写真・動画に焼き込んでいません。デモ素材を検出器の学習・調整や F1 の計算には使っていません。

| ファイル | 撮影者と作品 | ライセンス | 加工内容 |
|---|---|---|---|
| crossing.mp4、crossing.webm、crossing.webp | Basile Morin · [Shibuya Crossing, Tokyo, Japan (video)](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Tokyo,_Japan_(video).webm) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 等速の全編を無音化。カットに応じて拡大し、640×360、12 fpsに変換。プレビューは52.25秒付近の静止画 |
| qfront.webp | Hyppolyte de Saint-Rambert · [Shibuya Tokyo13](https://commons.wikimedia.org/wiki/File:Shibuya_Tokyo13.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 縮小、WebP変換 |
| station.webp | Dick Thomas Johnson · [Shibuya Crossing, 53134313563](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing_(53134313563).jpg) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | 縮小、WebP変換 |
| rain.webp | Dick Thomas Johnson · [Shibuya Crossing, 53083663621](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing_(53083663621).jpg) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | 縮小、WebP変換 |

## ビルド

ルートで `npm run pages` と `node eval/pages.cjs` を実行すると、同梱素材を使った公開用ファイルを `public/` に組み立てて検査できます。`python -m http.server --directory public 8000` などで配信します。動画のシークには HTTP Range 対応のサーバーを推奨します。GitHub Pages では `public/` の中身だけを `gh-pages` のルートに置いています。

素材を再変換する場合は動画の原本に対して `bash samples/encode.sh /path/to/source.webm` を実行します。写真は Commons の表示用JPEG（スタバ前は幅1,280、残り2枚は幅960）を sharp で幅1,008まで縮小し、拡大なし、WebP品質85で保存しました。配布ファイル自体の検算にはルートの SHA256SUMS を使います。

写真3枚の比較用データ `yolo.json` は[比較手順](../bench/YOLO11.md)の ONNX を使って `python -B bench/gallery.py /path/to/yolo11n-seg.onnx --pages` で作成します。比較結果は検出器への入力に使いません。ユーザーが選んだファイルやカメラには適用しません。
