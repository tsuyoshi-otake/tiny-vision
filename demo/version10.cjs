const fs=require('node:fs')
const assert=require('node:assert/strict')
const digest=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const read=p=>fs.readFileSync(p,'utf8')
const pct=n=>(100*n).toFixed(2)+'%'
const signed=n=>(n>0?'+':'')+(n*100).toFixed(2)
function report({check10:{v9,v10},bgtest10:bg,deltaF1,paired95},other) {
 const s=other.supplement10
 const rows=[
  ['重みと設定','3,037 B','3,064 B'],
  ['適合率',pct(v9.precision),pct(v10.precision)],
  ['再現率',pct(v9.recall),pct(v10.recall)],
  ['正検出',v9.tp,v10.tp],['誤検出',v9.fp,v10.fp],['見逃し',v9.fn,v10.fn],
  ['検出 F1',pct(v9.F1),pct(v10.F1)],
  ['人物注釈なしでの反応',bg.v9.positive+' / 150 枚',bg.v10.positive+' / 150 枚']
 ]
 const result=v10.F1>=.80?'この85枚では目標の80%に到達しました。':'この85枚では目標の80%に届きませんでした。'
 return `<section id="research" hidden>
 <div class="evidence"><div class="eyebrow">V9　/　V10　　 COCO TRAIN2017</div>
 <h1>未使用の85枚で人物検出を比較</h1>
 <div class="findings"><div>v9 の F1<strong>${pct(v9.F1)}</strong></div><div>v10 の F1<strong>${pct(v10.F1)}</strong></div><div>差（ポイント）<strong>${signed(deltaF1)}</strong></div></div>
 <p>立位に近い人物${v10.n}人が評価対象です。${result} 渋谷の動画はこの数値に含みません。</p>
 <table><thead><tr><th>指標</th><th>v9</th><th>v10</th></tr></thead><tbody>
 ${rows.map(row=>'<tr>'+row.map(cell=>'<td>'+cell+'</td>').join('')+'</tr>').join('')}
 </tbody></table>
 <p class="note">写真単位で1万回復元抽出した95%区間は、v10のF1が${paired95.v10.map(pct).join(' 〜 ')}、両版の差が${paired95.delta.map(signed).join(' 〜 ')}ポイントです。別に用意した人物注釈のない150枚はF1に含みません。</p></div>
 <div class="evidence"><div class="eyebrow">SUPPLEMENT　/　500 PHOTOS</div>
 <h2>別の500枚での結果</h2>
 <p>同じ姿勢条件で${s.v10.n}人を採点し、F1はv9が${pct(s.v9.F1)}、v10が${pct(s.v10.F1)}でした。対象とした写真のライセンス区分が違うため、85枚の主評価とは別に集計しています。</p></div>
 <div class="evidence"><div class="eyebrow">METHOD　/　+27 B</div>
 <h2>近くの人と輪郭を手がかりにする</h2>
 <p>v9と同様に1枚を4通りの見え方で調べます。v10では、信頼度の高い人が複数いて、候補と同じくらいの大きさと高さに写っている人がいれば、候補を拾いやすくします。判定が微妙な枠では、頭や胴の輪郭も調べてスコアを調整します。</p>
 <p>動画を一時停止し、同じフレームでv9とv10を切り替えてみてください。人物の枠やマスクの描画は端末上で行います。</p></div>
 <div class="evidence"><div class="eyebrow">PROTOCOL　/　IoU 0.50</div>
 <h2>評価の範囲</h2>
 <p>全身の高さが75画素以上で、肩・腰・足首が確認できる立位に近い人物が対象です。標準設定で検出した枠を、重なりの指標であるIoUが0.50以上の正解枠と一対一で対応付けます。除外枠とのみ0.50以上重なった検出は数えません。マスクの精度や追跡の正しさは測っていません。</p></div>
 </section>`
}
module.exports=function make10({pages,scenes,gallery}) {
 const weights=fs.readFileSync('release/vision-3k-v10.bin'),code=read('release/tiny-vision-3k-v10.js')
 const before=fs.readFileSync('release/vision-3k-v9.bin')
 function verified(name){
  const base='results/eval10/'+name+'/'
  const freeze=read(base+'freeze.json'),locked=JSON.parse(freeze),summary=JSON.parse(read(base+'summary.json'))
  assert.equal(digest(freeze),summary.freezeSha256)
  assert.equal(digest(weights),locked.v10.weights)
  assert.equal(digest(code),locked.v10.code)
  assert.equal(digest(before),locked.v9.weights)
  assert.equal(digest(read('release/tiny-vision-3k-v9.js')),locked.v9.code)
  return summary
 }
 const summary=verified('primary'),other=verified('supplementary')
 const data={pages,scenes,gallery,model:weights.toString('base64'),before:before.subarray(0,-276).toString('base64')}
 // v10 extends the original v9 detector. Expose that same class for the switch.
 const engine=code+'\nconst V1={BodyDetector:MultiViewDetector,HumanMask};'
 const template=read('demo/index.html')
 const screen=template.slice(0,template.indexOf('<section id="research"'))
 const end=template.slice(template.indexOf('<section id="classify"'))
 const page=screen.replaceAll('3K v8','3K v10').replace('前回 v7','前回 v9').replace('今回 v8','実験 v10')
  .replace('v7とv8','v9とv10').replaceAll('3,026 B','3,064 B')+report(summary,other)+end
  .replace('2,254 B','2,292 B').replace('設定9 B','設定20 B、マスクに基づく補正21 B、混雑時の設定6 B')
  .replace('3,026 B','3,064 B').replace('2,628 B','2,761 B')
 const ui=read('demo/app.js').split('const [v7,v8]=bundle.metrics.check8')[0]
  .replaceAll('2132','2265').replace('2,904バイト','3,037バイト')
  .replace('人物の候補を見つけた後に、周囲の色や輪郭を調べて誤検出を減らします。','周囲の人の大きさや位置と、頭や胴の輪郭を使って判定します。')
  .replace('vision-3k-v8.bin','vision-3k-v10.bin')+'\n})()'
 assert(!/bundle\.metrics|2132|v7/.test(ui))
 const html=page.replace('/*CSS*/',()=>read('demo/style.css')).replace('/*ENGINE*/',()=>engine)
  .replace('/*CODE*/',()=>'const bundle='+JSON.stringify(data)+';\n'+ui)
 fs.writeFileSync(pages?'public/v10.html':'release/tiny-vision-3k-v10.html',html)
}
