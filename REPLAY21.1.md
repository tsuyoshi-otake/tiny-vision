# tiny-vision 5K v21.1 の再現手順

## 保存した検出結果から再計算する

Node.js 24.22.3、Python 3.12、NumPy、GNU coreutils を使いました。リポジトリのルートで実行します。集計には保存済みの予測を使います。

~~~sh
set -eu
sha256sum --quiet -c SHA256SUMS
npm run build
node model-bytes.cjs
npm run pages
npm test
node eval/pages.cjs
sha256sum --quiet -c results/v21.1-frozen.sha256
python -B eval/pose11.py --check
python -B eval/groups11.py --check
python -B eval/paired11.py
sha256sum --quiet -c SHA256SUMS
~~~

[重みと設定](release/vision-5k-v21.bin)は4,724 Bです。検出器のJavaScriptと重みはv21と同一です。3行目は表示を更新した単体HTMLです。

~~~text
db81bf627deb319771110a69823009b3d04e922a85b9893a98f71ecc33d0fad3  release/tiny-vision-5k-v21.js
ac10aab589f478f547c0985890882426f70a3145f715f2f4c5bc3b9db05f3afa  release/vision-5k-v21.bin
785e1d15b59b2f61f8408497eff0e4edd325e36e76c459be0e39753081699e55  release/tiny-vision-5k-v21.1.html
~~~

[v21の検証手順](REPLAY21.md)に圧縮形式、判定設定、写真での測定方法を記載しています。COCO val2017の固定200枚で、高さ32画素以上の非群衆人物を対象にIoU 0.50以上で1対1に対応させました。標準設定は正検出385人、誤検出132件、見逃し409人で、F1は58.73%です。同条件のYOLO11n-segの81.38%まで22.65ポイントの差があります。

## 動画の枠の揺れ

描画時に時定数30msの指数平滑化を2段重ね、枠の位置と大きさが急に変わるのを抑えました。移動中は直近の映像から推定した移動量を使って最大60ms分の遅れを補います。補正幅は観測した移動量の半分までです。検出器、追跡ID、人数の計算、見失った後に破線を残す条件は従来通りです。

渋谷の動画で、同じIDの実線枠を3描画連続で比較しました。各辺の移動量が前回から何px変わったかを調べ、4辺の最大値を記録しています。表はその95パーセンタイルで、単位はpx/描画²です。入力幅512px、描画面640×360、描画60Hzの場合です。

| 推論間隔 | 想定遅延 | v21 | v21.1 | 実線枠の平均IoU |
|---:|---:|---:|---:|---:|
| 120ms | 80ms | 3.16 | 1.73 | 0.698 → 0.712 |
| 200ms | 160ms | 2.98 | 1.79 | 0.636 → 0.647 |
| 320ms | 280ms | 2.45 | 1.64 | 0.561 → 0.574 |

入力幅384/512px、描画30/60Hz、上記3種類の遅延を組み合わせた12条件すべてで、揺れの指標は32〜47%低下しました。すべての描画でID、スコア、移動履歴、実線と破線の数、破線の透明度が一致しました。正解枠との平均IoUも12条件で上がりました。IoU 0.50以上で一致した実線枠は3条件で増加、1条件で同数、8条件で減少しました。表の想定遅延160msでは5通りの開始位置の合計で496から494に減りました。

これは学習に使用したデモ動画で描画の挙動を調べた結果です。未知の動画に対する検出精度はこの結果から推定できません。ブラウザーでの実測は次節に記載します。25fpsの映像から重複を除いて579フレームを抽出しました。冒頭と場面転換直後を除く注釈付き19場面の描画比較には、このうち577フレームを使い、各場面の直前1.2秒間を再現しました。v21の高速検出結果と256×144の動き推定を両版で共有しています。推論の開始位置を映像1コマずつ変えて各3/5/8通り繰り返し、0.4秒以降の枠の揺れと各場面の最終フレームでの重なりを測りました。同じ場面の繰り返しを含みます。IoUはスコア順に未割り当ての正解枠との最大値を求め、0.50以上ならその正解枠を割り当て、全実線枠で平均しました。

比較元の描画処理は[保存済みのv21](release/tiny-vision-5k-v21.html)から読み込みます。Node.jsとFFmpegで再現できます。結果は [overlay21.json](results/overlay21.json) に記録しています。

```sh
node eval/motion.cjs
node eval/smooth21.cjs
node bench/overlay21.cjs > /tmp/overlay21.json
cmp /tmp/overlay21.json results/overlay21.json
```

## Chromiumでの再生

[測定値](results/playback21.1.json)のキーは実行順に 21a、21.1a、21.1b、21b、21.1c、21.1d、21d、21e、21.1e です。PythonのPlaywrightとChromiumを使い、渋谷の動画を各8秒間再生しました。5回目の21.1cでしきい値を連続で操作し、その後は通常再生で新旧の順番を入れ替えました。旧版は[v21のコミット](https://github.com/tsuyoshi-otake/tiny-vision/tree/52561108255a40efa56a46a6a95a26ccaabf4164)で生成した public フォルダーを指定してください。時間とコマ落ちは実行環境で変わります。

~~~sh
npm run pages
python -B bench/playback.py --directory ../v21/public
python -B bench/playback.py
python -B bench/playback.py
python -B bench/playback.py --directory ../v21/public
python -B bench/playback.py --controls
python -B bench/playback.py
python -B bench/playback.py --directory ../v21/public
python -B bench/playback.py --directory ../v21/public
python -B bench/playback.py
~~~
