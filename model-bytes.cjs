// The build, README and both HTML files use the same list of binary fields.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const fmt=n=>n.toLocaleString('en-US')
const cap=5000
function layout(model){
 // Positions below refer to stored bytes. Compare the components only
 // after restoring the fixed layout of the original v20 detector.
 const fixed=Buffer.from(require('./pack21.cjs').expand21(model.subarray(0,4721)))
 const rows=[],totals={weights:0,settings:0,header:0,reserved:0}
 let pos=0
 const add=(label,size,description,kind='weights')=>{
  assert.ok(Number.isInteger(size)&&size>0&&kind in totals)
  rows.push({label,size,description,start:pos,kind})
  totals[kind]+=size
  pos+=size
 }
 const settings=(label,size,description)=>add(label,size,description,'settings')
 const check=(name,end)=>{
  const bytes=fs.readFileSync('person/'+name+'.bin')
  assert.deepEqual(fixed.subarray(end-bytes.length,end),bytes,name)
 }
 add('圧縮ヘッダー',8,'適応型rANSの初期状態4 B、展開したデータの破損を検出するCRC-32が4 B','header')
 const layers=[1080,1152,1152,1152,384]
 const compressed=[345,402,391,384,130]
 for(let i=0;i<5;i++){
  add('基本の畳み込み 第'+(i+1)+'層',compressed[i],fmt(layers[i])+'個の3ビット係数。圧縮前は'+layers[i]*3/8+' B')
 }
 add('基本の各層の倍率とバイアス',139,'圧縮前は5層 × 8組 × 4 Bで160 B。各値は16ビット浮動小数点')
 add('基本の出力層',30,'人物スコアと枠の位置・大きさ。4ビット係数40個で20 B、倍率とバイアスで10 B')
 check('stage',1887)
 add('候補の採点',207,'圧縮前は4組 × 60 Bで240 B。各組は4ビット係数108個と倍率・バイアス・出力係数')
 add('輪郭と色の採点',107,'圧縮前は4ビット係数224個で112 B、倍率などで6 B')
 settings('判定しきい値',1,'基本の検出スコアの下限を調整')
 add('予約領域',1,'未使用の1 Bもファイル容量に算入','reserved')
 settings('候補の統合と補正',12,'圧縮前は統合の設定7 Bとサイズ・高速処理の補正6 B')
 settings('横幅の広い姿勢と遠景',18,'圧縮前は横方向の縮小と下端の補正12 B、遠景の探索11 B')
 settings('拡大・画面端・隣接',35,'圧縮前は拡大14 B、端の補完15 B、複数の走査の照合13 B')
 add('画面端と隣り合う人の再判定',68,'8ビット係数48個で48 B、倍率と補正値で20 B')
 check('score',2393)
 const packRank=require('./pack-rank.cjs')
 const detail=packRank(fs.readFileSync('person/detail.bin'),16)
 add('見逃し候補の再判定',detail.length,'位置関係51個、輪郭448個、色112個の係数を534 Bに圧縮。倍率とバイアス16 B')
 assert.deepEqual(fixed.subarray(2393,2943),detail)
 settings('追加走査の設定',24,'画像の回転、6段階の縮尺、候補の統合など。圧縮前は25 B')
 assert.equal(pos,2852)
 const deltaStart=pos
 for(const [name,shared,sizes,affine] of [['追加検出A',3,[162,45],41],['追加検出B',2,[305,291,82],65]]){
  for(const [i,size] of sizes.entries()){
   const k=i+shared
   add(name+' 第'+(k+1)+'層',size,(shared===3?'基本':'追加検出A')+'の第'+(k+1)+'層との重みの差分を圧縮。対象は'+fmt(layers[k])+'個。圧縮前は'+layers[k]*3/8+' B')
  }
  add(name+'の倍率とバイアス',affine,'圧縮前は'+(5-shared)+'層 × 8組 × 4 Bで'+32*(5-shared)+' B')
  add(name+'の出力層',15,'圧縮前は4ビット係数40個で20 B、倍率とバイアスで10 B')
 }
 assert.equal(pos-deltaStart,1021)
 check('deltas18',4124)
 const rank=fs.readFileSync('person/rank.bin')
 const head=fs.readFileSync('person/head.bin')
 let rankOffset=4124
 for(const [label,description,bytes] of [
  ['追加検出Aの再判定','153個の係数',rank.subarray(0,165)],
  ['追加検出Bの再判定','153個の係数',rank.subarray(165)],
  ['頭と肩の採点','輪郭の向き320個と強さ40個の係数',head]
 ]){
  const data=packRank(bytes)
  add(label,data.length,description+'を'+(data.length-12)+' Bに圧縮。倍率とバイアス12 B')
  assert.deepEqual(fixed.subarray(rankOffset,rankOffset+data.length),data,label)
  rankOffset+=data.length
 }
 settings('写真と動画の判定設定',17,'圧縮前は探索と統合6 B、頭部の加点3 B、動画の縮尺と範囲4 B、候補の制限5 B')
 settings('近景の頭部と遠景の補正',4,'圧縮前は頭部加点の強さ・開始位置・傾きで3 B、遠景の加点と大きさ・人数の基準で4 B')
 add('基本枠の大きさの補正',1,'追加検出A・Bの幅と高さを反映する共通係数')
 check('vote17',4787)
 settings('人が多い写真の遠景探索',4,'人数と縮尺の条件2 B、採用基準と足元の並びへの加点2 B')
 add('遠景候補の再判定',54,'周囲と見た目の45項目と頭部の計46係数で46 B、倍率とバイアスで8 B')
 check('far17',4845)
 settings('混雑時の追加検出B',2,'基本検出が3人以上で候補を最大32件に増やす設定です。人数と上限が各1 B')
 settings('追加検出Aの重なり対策',1,'圧縮前は最高得点の枠を残す重なりの基準（IoU 0.47）と、追加時の減点（0.40）が各1 B')
 add('基本枠の再確認用の係数',116,'外見や位置関係55項目、4系統の枠との一致度32項目、A・Bの特徴の平均と差48項目をRice符号で圧縮')
 add('再確認用の倍率とバイアス',8,'32ビット浮動小数点2個で、各4 B')
 assert.equal(pos,4717)
 settings('再確認の条件',7,'近景の高さ60%、標準の採用基準20%、画面端までの余白2%、保護するスコア1.70、遠景・混雑優先の高さ75画素、位置の一致度を加味した平均点の基準−1.00、採用基準30%を各1 Bで保存')
 settings('基本検出が0件のときの再判定',1,'通常の候補を再採点するときの許容幅0.40を100倍して保存。新たな画像走査は不要')
 add('遠景・混雑の追加判定',84,'候補の位置、頭や体の特徴、周囲の枠や4系統の候補との一致度を表す84項目の係数を各1 Bで保存')
 add('追加判定の倍率とバイアス',8,'32ビット浮動小数点2個で、各4 B')
 settings('遠景・混雑の再採点条件',10,'高さ75画素、許容幅0.40、基本枠3人、採用基準30%と35%、混合比50%、高さ補正用の90画素と50画素、得点の下限−6と上限4を各1 Bで保存')
 settings('写真の小さな人物と誤検出の再確認',2,'基本枠が2人以上の写真で小さな人物を再採点。頭や周囲の裏付けが弱い基本枠にも使う採用基準35%と合わせて各1 B')
 settings('動画再生時の混雑対策',3,'追加検出Aを実行する縮尺の間隔2、採用に必要な基本枠3人、基本枠との一致を調べる得点幅0.20を各1 Bで保存')
 assert.equal(pos,4832)
 add('重なって見える人の再判定',74,'枠の位置や得点など34項目と、5系統の候補との一致度など各8項目。計74個の8ビット係数')
 add('重なりの再判定用の倍率とバイアス',8,'32ビット浮動小数点2個で、各4 B')
 settings('隣の人の枠を追加する条件',3,'採用基準20%、候補と基本枠の重なりの上限0.55、再確認後の枠と基本枠の一致度の下限0.90を各1 Bで保存')
 assert.equal(pos,model.length,'unaccounted or overlapping model bytes')
 assert.ok(pos<=cap)
 return {rows,totals,total:pos}
}
function describe(model){
 const {rows,totals,total}=layout(model)
 const groups=[['weights','重み・係数'],['settings','判定設定'],['header','圧縮ヘッダー'],['reserved','予約領域']]
 const summary=groups.map(([k,label])=>label+' '+fmt(totals[k])+' B').join(' ＋ ')
 const notes=[
  '先頭4,717 Bは、位置0〜3の初期状態、4〜7のCRC-32、8〜4716の符号列です。展開後の4,973 BをCRC-32で検査します。位置4717〜4826には設定8 Bと遠景・混雑の追加判定用の102 Bをそのまま保存します。位置4827〜4831の5 Bは写真用2 Bと動画用3 Bです。位置4832〜4916の85 Bは重なって見える人の再判定に使います。末尾の合計200 BはCRC-32の検査範囲外です。',
  '写真と一時停止中の映像で追加検出を有効にし、枠の再確認を「標準」にすると、基本枠との重なり（IoU）が0.36以上0.55未満の候補を調べます。再確認後も基本枠とIoUが0.90以上の枠が残り、隣の人と判断できた場合に、元の枠を残して枠を追加します。',
  '適応型rANSの頻度表は、復号済みの値から逐次更新します。表の容量は各項目の復号時に実際に読み込むバイト数です。左右反転で復元するフィルターは重複して保存しません。',
  '追加検出Aは小さな人物を含めて複数の縮尺で探します。Bは座位や画面端などの学習例を増やした検出器です。Aは基本の第1〜3層、Bは第1〜2層を共有します。保存する差分の基準は、Aでは基本の重み、BではAの重みです。',
  '追加検出A・Bの再判定は、それぞれ位置関係など45個と候補の特徴108個を使います。見逃し候補、追加検出A・B、頭部と基本枠の再判定用の8ビット係数は、Rice符号（k＝5）で元の値を完全に復元できる形に圧縮しました。各組の倍率とバイアスは32ビット浮動小数点です。',
  '追跡に必要な追加の重みは0 Bです。JavaScript、WebAssembly、画像・動画、作業メモリは配布バイナリの外にあります。推論を速くするために起動時に作る数値表は実行環境ごとに10,280 Bを使います。'
 ]
 const range=r=>r.start+(r.size>1?'〜'+(r.start+r.size-1):'')
 const position='位置はファイル先頭を0とし、両端のバイトを含みます。'
 const heading='重みと判定設定の内訳'
 const values=[...groups.map(([k,label])=>[label,totals[k]]),['空き',cap-total]]
 const html='<details id="model-size"><summary>'+heading+' <span>'+fmt(total)+' / 5,000 B</span></summary>'+
  '<p>ダウンロードできる重みファイルは <b id="detectorBytes">'+fmt(total)+'</b> B です。残りは <b>'+fmt(cap-total)+' B</b> です。</p>'+
  '<div class="usage" aria-hidden="true">'+values.map(([,n])=>'<i style="width:'+n/50+'%"></i>').join('')+'</div>'+
  '<ul class="allocation">'+values.map(([label,n])=>'<li>'+label+' <b>'+fmt(n)+' B</b></li>').join('')+'</ul>'+
  '<p>'+position+'</p><table class="byte-table"><thead><tr><th scope="col">用途</th><th scope="col">容量</th><th scope="col">保存する内容</th></tr></thead><tbody>'+
  rows.map(r=>'<tr data-start="'+r.start+'"><th scope="row">'+r.label+'<small>位置 '+range(r)+'</small></th><td>'+fmt(r.size)+' B</td><td>'+r.description+'</td></tr>').join('')+
  '</tbody><tfoot><tr><th scope="row">合計</th><td>'+fmt(total)+' B</td><td>上限5,000 B</td></tr></tfoot></table>'+
  notes.map(s=>'<p>'+s+'</p>').join('')+'<p>COCOやPenn-Fudanなどで学習した非商用の研究用モデルです。</p></details>'
 const md=['<!-- model-bytes -->','## '+heading,'',
  '[重みファイル](release/vision-5k-v24.bin)の合計は **'+fmt(total)+' / 5,000 B** です。残りは **'+fmt(cap-total)+' B** です。','',
  summary+' ＝ **'+fmt(total)+' B**','',
  position,'',
  '| 位置 | 用途 | 容量 | 保存する内容 |','|---:|---|---:|---|',
  ...rows.map(r=>'| '+range(r)+' | '+r.label+' | '+fmt(r.size)+' B | '+r.description+' |'),
  '| | **合計** | **'+fmt(total)+' B** | |','',...notes.flatMap(s=>[s,'']),'<!-- /model-bytes -->'].join('\n')
 return {html,md}
}
module.exports={layout,describe}
if(require.main===module){
 const {md}=describe(fs.readFileSync('release/vision-5k-v24.bin'))
 const file='README.md',src=fs.readFileSync(file,'utf8')
 const re=/<!-- model-bytes -->[\s\S]*?<!-- \/model-bytes -->/
 assert.ok(re.test(src),'missing byte table markers')
 fs.writeFileSync(file,src.replace(re,()=>md))
}
