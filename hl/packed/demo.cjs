// Standalone demo. The original 4805-byte shared model, the scoring head
// and the model accounting outside the 30 settings bytes remain intact.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const read=p=>fs.readFileSync(path.join(__dirname,p))
const prior=read('../sprint/tiny-vision-5k-v26.4.js').toString()
const engine=read('tiny-vision-5k-v26.5.js').toString()
const weights=read('vision-5k-v26.5.bin')
const prev=read('../../release/vision-5k-v26.bin')
let html=read('../sprint/tiny-vision-5k-v26.4.html').toString()
function change(a,b){assert.equal(html.split(a).length,2);html=html.replace(a,()=>b)}
change(prior,engine)
change(prev.toString('base64'),weights.toString('base64'))
change('vision-5k-v26.bin','vision-5k-v26.5.bin')
html=html.replaceAll('5K v26.4 HL','5K v26.5 HL')
change('<td>T27M</td>','<td>T27H</td>')
const {policy}=new(require('./tiny-vision-5k-v26.5.js'))(weights,{simd:false}).mix
const direction=policy.dx?'横':'縦'
const row=(pos,label,n,desc)=>'<tr data-start="'+pos+'"><th scope="row">'+label+
 '<small>位置 '+pos+'〜'+(pos+n-1)+'</small></th><td>'+n+' B</td><td>'+desc+'</td></tr>'
const original=html.match(/<tr data-start="4839">.*?<\/tr>/)[0]
change(original,row(4839,'写真の候補生成と採否の条件',26,'従来の30 Bを可逆圧縮。基本設定8 Bと4種類の画像変換18 B')+
 row(4865,'HLの学習済み探索規則',4,direction+'方向の明暗差を'+(1<<policy.shift)+'地点で測定。平均の整数部が'+
 policy.cut+'以下なら'+policy.left.join('→')+'、それ以外は'+policy.right.join('→')))
change('<ul class="allocation">','<p id="hl-rule"><strong>HLの学習済み探索規則 4 B をモデルの5,000 Bに含めました。</strong> '+
 '判定設定168 Bの内訳は、従来の設定164 Bと探索規則4 Bです。特徴量を計算し、規則を実行するコードはJavaScript側にあります。</p>'+
 '<ul class="allocation">')
const rows=[...html.matchAll(/<tr data-start="(\d+)">.*?<\/th><td>([\d,]+) B<\/td>/g)]
assert.equal(rows.length,55)
let offset=0
for(const [,at,n] of rows){assert.equal(+at,offset);offset+=Number(n.replaceAll(',',''))}
assert.equal(offset,weights.length)
assert(!html.includes('T27M')&&!html.includes('v26.4'))
assert(html.includes(engine))
const bundle=JSON.parse(html.split('const bundle=')[1].split(';\n')[0])
assert.deepEqual(Buffer.from(bundle.model,'base64'),weights)
assert.deepEqual(bundle.scenes,[])
fs.writeFileSync(path.join(__dirname,'tiny-vision-5k-v26.5.html'),html)
console.log('HTML',Buffer.byteLength(html),rows.length,'rows',offset,'bytes')
