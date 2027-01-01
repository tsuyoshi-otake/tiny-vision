// The build, README and both HTML files use the same list of binary fields.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const fmt=n=>n.toLocaleString('en-US')
const cap=5000
const {expand25}=require('./pack25.cjs')
function layout(model){
 const rows=[],totals={weights:0,settings:0,header:0,reserved:0}
 const add=(label,description,kind='weights')=>rows.push({label,description,kind})
 const settings=(label,description)=>add(label,description,'settings')
 add('圧縮ヘッダー','適応型rANSの初期状態4 Bと、展開後の全データを検査するCRC-32の4 B','header')
 const layers=[1080,1152,1152,1152,384]
 function kernels(name,shared,reference){
  for(let i=shared;i<layers.length;i++){
   const n=layers[i],prefix=reference?reference+'の同じ層との差分。':''
   add(name+' 第'+(i+1)+'層',prefix+fmt(n)+'個の係数を3ビットずつ並べると'+n*3/8+' B')
  }
  const count=5-shared
  add(name+'の倍率とバイアス','圧縮前は'+count+'層 × 8組 × 4 Bで'+32*count+' B。各値は16ビット浮動小数点')
  add(name+'の出力層','圧縮前は30 B。人物スコアと枠の位置・大きさを決める4ビット係数40個と倍率・バイアス10 B')
 }
 kernels('基本の畳み込み',0)
 add('候補の採点','圧縮前は4組 × 60 Bで240 B。各組は4ビット係数108個と倍率・バイアス・出力係数')
 add('輪郭と色の採点','圧縮前は118 B。4ビット係数224個で112 B、倍率などで6 B')
 settings('判定しきい値','基本の検出スコアの下限を調整する1 B')
 add('予約領域','未使用の1 Bもファイル容量に算入','reserved')
 settings('候補の統合と補正','圧縮前は13 B。統合の設定7 Bとサイズ・高速処理の補正6 B')
 settings('横幅の広い姿勢と遠景','圧縮前は23 B。横方向の縮小と下端の補正12 B、遠景の探索11 B')
 settings('拡大・画面端・隣接','圧縮前は42 B。拡大14 B、端の補完15 B、複数の走査の照合13 B')
 add('画面端と隣り合う人の再判定','圧縮前は68 B。8ビット係数48個と倍率・補正値20 B')
 add('見逃し候補の再判定','圧縮前は627 B。位置関係51個、輪郭448個、色112個の8ビット係数と倍率・バイアス16 B')
 settings('追加走査の設定','圧縮前は25 B。画像の回転、6段階の縮尺、候補の統合など')
 kernels('追加検出A',3,'基本')
 kernels('追加検出B',2,'追加検出A')
 for(const name of ['追加検出A','追加検出B']){
  add(name+'の再判定','圧縮前は165 B。位置関係など45個と候補の特徴108個の8ビット係数、倍率・バイアス12 B')
 }
 add('頭と肩の採点','圧縮前は372 B。輪郭の向き320個と強さ40個の8ビット係数、倍率・バイアス12 B')
 settings('写真と動画の判定設定','圧縮前は18 B。探索と統合6 B、頭部の加点3 B、動画の縮尺と範囲4 B、候補の制限5 B')
 settings('近景の頭部と遠景の補正','圧縮前は7 B。頭部加点の強さ・開始位置・傾きで3 B、遠景の加点と大きさ・人数の基準で4 B')
 add('基本枠の大きさの補正','追加検出A・Bの幅と高さを反映する共通係数1 B')
 settings('人が多い写真の遠景探索','圧縮前は4 B。人数と縮尺の条件2 B、採用基準と足元の並びへの加点2 B')
 add('遠景候補の再判定','圧縮前は54 B。周囲と見た目の45項目と頭部の計46係数で46 B、倍率・バイアスで8 B')
 settings('混雑時の追加検出B','圧縮前は2 B。基本検出が3人以上なら候補を最大32件に増やすための人数と上限')
 settings('追加検出Aの重なり対策','圧縮前は2 B。最高得点の枠を残す重なりの基準（IoU 0.47）と、追加時の減点（0.40）')
 add('基本枠の再確認用の係数','圧縮前は135 B。外見や位置関係55項目、4系統の枠との一致度32項目、A・Bの特徴の平均と差48項目')
 const affine='32ビット浮動小数点2個で各4 B。8 Bをそのまま保存'
 add('再確認用の倍率とバイアス',affine)
 settings('再確認の条件','圧縮前は7 B。近景の高さ60%、標準の採用基準20%、画面端までの余白2%、保護するスコア1.70、遠景・混雑優先の高さ75画素、平均点の基準−1.00、採用基準30%')
 settings('基本検出が0件のときの再判定','圧縮前は1 B。通常の候補を再採点するときの許容幅0.40を100倍した値')
 add('遠景・混雑の追加判定','圧縮前は84 B。候補の位置、頭や体の特徴、周囲の枠や4系統の候補との一致度を表す84個の8ビット係数')
 add('追加判定の倍率とバイアス',affine)
 settings('遠景・混雑の再採点条件','圧縮前は10 B。高さ75画素、許容幅0.40、基本枠3人、採用基準30%と35%、混合比50%、高さ補正用の90画素と50画素、得点の下限−6と上限4')
 settings('写真の小さな人物と誤検出の再確認','圧縮前は2 B。小さな人物を再採点する最低人数2人と、頭や周囲の裏付けが弱い基本枠にも使う採用基準35%')
 settings('動画再生時の混雑対策','圧縮前は3 B。追加検出Aを実行する縮尺の間隔2、採用に必要な基本枠3人、基本枠との一致を調べる得点幅0.20')
 add('重なって見える人の再判定','圧縮前は74 B。枠の位置や得点など34項目と、5系統の候補との一致度など各8項目の8ビット係数')
 add('重なりの再判定用の倍率とバイアス',affine)
 settings('隣の人の枠を追加する条件','圧縮前は3 B。採用基準20%、候補と基本枠の重なりの上限0.55、再確認後の枠と基本枠の一致度の下限0.90')

 // A single rANS stream spans all fields. Record the physical read ranges
 // during decoding, so the table follows the exact binary being published.
 let count=0,total=0
 const mixed=model.length===5000
 const stream=mixed?model.subarray(0,4805):model
 const expanded=expand25(stream,(i,start,size)=>{
  assert.equal(i,count++)
  assert.equal(start,total)
  assert.ok(rows[i]&&size>0)
  Object.assign(rows[i],{start,size})
  totals[rows[i].kind]+=size
  total+=size
 })
 assert.equal(count,rows.length)
 if(mixed){
  assert.equal(model.toString('ascii',4805,4809),'T27M')
  assert.equal(require('node:zlib').crc32(model.subarray(0,4996)),model.readUInt32LE(4996))
  function append(size,label,description,kind='weights'){
   rows.push({label,description,kind,start:total,size})
   totals[kind]+=size
   total+=size
  }
  append(4,'併用版の形式識別子','T27M','header')
  append(30,'Bの追加出力層','4ビット係数40個と倍率・バイアス10 B')
  append(30,'写真の候補生成と採否の条件','出力の基準比と候補数、画像変換4種、検出結果の照合と追加の条件','settings')
  append(127,'写真の候補の採点','8ビット係数115個、倍率8個、切片4 B')
  append(4,'併用版の検査値','先頭4,996 BのCRC-32','header')
 }
 assert.equal(total,model.length)
 assert.ok(total<=cap)
 return {rows,totals,total,expandedSize:expanded.length}
}
function describe(model){
 const {rows,totals,total,expandedSize}=layout(model)
 const mixed=total===5000
 const groups=[['weights','重み・係数'],['settings','判定設定'],['header',mixed?'ヘッダー・識別子・検査値':'圧縮ヘッダー'],['reserved','予約領域']]
 const summary=groups.map(([k,label])=>label+' '+fmt(totals[k])+' B').join(' ＋ ')
 const notes=[
  '位置0〜3は初期状態、4〜7はCRC-32、8〜'+(mixed?4804:total-1)+'は適応型rANSの符号列です。展開後の'+fmt(expandedSize)+' B全体をCRC-32で検査します。設定を変える場合は展開した値を変更して再圧縮します。',
  '写真と一時停止中の映像で追加検出を有効にし、枠の再確認を「標準」にすると、基本枠との重なり（IoU）が0.36以上0.55未満の候補を調べます。再確認後も基本枠とIoUが0.90以上の枠が残り、隣の人と判断できた場合に、元の枠を残して枠を追加します。',
  '畳み込みの係数は左右反転で復元できる部分を省きます。表の3ビット換算は係数をそのまま並べた場合の容量です。展開後のデータでは畳み込みの係数に専用の圧縮形式を使っています。',
  '追加検出Aは小さな人物を含めて複数の縮尺で探します。Bは座位や画面端などの学習例を増やした検出器です。Aは基本の第1〜3層、Bは第1〜2層を共有します。保存する差分の基準は、Aでは基本の重み、BではAの重みです。',
  '復号済みの係数から次の値を予測し、差分を可逆圧縮します。再判定用の8ビット係数では、差分を符号込みで表し、上位4ビットの出現頻度を逐次更新します。下位4ビットと32ビット浮動小数点の倍率・バイアスは元の精度を保ちます。',
  '追跡に必要な追加の重みは0 Bです。JavaScript、WebAssembly、画像・動画、作業メモリは配布バイナリの外にあります。推論を速くするために起動時に作る数値表は実行環境ごとに10,280 Bを使います。'
 ]
 if(mixed)notes.unshift('先頭4,805 Bが動画と従来の写真用のモデルです。末尾195 Bは写真の再判定に使います。反転設定4個の上位7ビットずつに、候補を追加するための条件も格納しています。')
 const range=r=>r.start+(r.size>1?'〜'+(r.start+r.size-1):'')
 const position='位置は配布ファイルの先頭を0とし、両端を含みます。圧縮後の容量は各項目の復号時に読み込むバイト数です。'+(mixed?'先頭4,805 Bは一括で復号します。':'全項目をまとめて圧縮するため、個別の区間だけでは復元できません。')
 const heading='重みと判定設定の内訳'
 const values=[...groups.map(([k,label])=>[label,totals[k]]),['空き',cap-total]]
 const html='<details id="model-size"><summary>'+heading+' <span>'+fmt(total)+' / 5,000 B</span></summary>'+
  '<p>ダウンロードできる重みファイルは <b id="detectorBytes">'+fmt(total)+'</b> B です。残りは <b>'+fmt(cap-total)+' B</b> です。</p>'+
  '<div class="usage" aria-hidden="true">'+values.map(([,n])=>'<i style="width:'+n/50+'%"></i>').join('')+'</div>'+
  '<ul class="allocation">'+values.map(([label,n])=>'<li>'+label+' <b>'+fmt(n)+' B</b></li>').join('')+'</ul>'+
  '<p>'+position+'</p><table class="byte-table"><thead><tr><th scope="col">用途</th><th scope="col">圧縮後</th><th scope="col">保存する内容</th></tr></thead><tbody>'+
  rows.map(r=>'<tr data-start="'+r.start+'"><th scope="row">'+r.label+'<small>位置 '+range(r)+'</small></th><td>'+fmt(r.size)+' B</td><td>'+r.description+'</td></tr>').join('')+
  '</tbody><tfoot><tr><th scope="row">合計</th><td>'+fmt(total)+' B</td><td>上限5,000 B</td></tr></tfoot></table>'+
  notes.map(s=>'<p>'+s+'</p>').join('')+'<p>COCOやPenn-Fudanなどで学習した非商用の研究用モデルです。</p></details>'
 const md=['<!-- model-bytes -->','## '+heading,'',
  '[重みファイル](release/vision-5k-'+(mixed?'v26':'v25')+'.bin)の合計は **'+fmt(total)+' / 5,000 B** です。残りは **'+fmt(cap-total)+' B** です。','',
  summary+' ＝ **'+fmt(total)+' B**','',
  position,'',
  '| 位置 | 用途 | 圧縮後 | 保存する内容 |','|---:|---|---:|---|',
  ...rows.map(r=>'| '+range(r)+' | '+r.label+' | '+fmt(r.size)+' B | '+r.description+' |'),
  '| | **合計** | **'+fmt(total)+' B** | |','',...notes.flatMap(s=>[s,'']),'<!-- /model-bytes -->'].join('\n')
 return {html,md}
}
module.exports={layout,describe}
if(require.main===module){
 const {md}=describe(fs.readFileSync('release/vision-5k-v26.bin'))
 const file='README.md',src=fs.readFileSync(file,'utf8')
 const re=/<!-- model-bytes -->[\s\S]*?<!-- \/model-bytes -->/
 assert.ok(re.test(src),'missing byte table markers')
 fs.writeFileSync(file,src.replace(re,()=>md))
}
