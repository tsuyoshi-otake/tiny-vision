// The regular demo stays on v8. Build a second page from the same sample
// allowlist, controls and inference code with a different experiment report.
const fs=require('node:fs')
const assert=require('node:assert/strict')
const digest=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const read=p=>fs.readFileSync(p,'utf8')
const pct=n=>(100*n).toFixed(2)+'%'
function report({check9:{v8,v9},bgtest9:bg,deltaF1,paired95}) {
 const rows=[
  ['学習済みの重みと設定','3,026 B','3,037 B'],
  ['適合率',pct(v8.precision),pct(v9.precision)],
  ['再現率',pct(v8.recall),pct(v9.recall)],
  ['正検出',v8.tp,v9.tp],['誤検出',v8.fp,v9.fp],['見逃し',v8.fn,v9.fn],
  ['検出 F1',pct(v8.F1),pct(v9.F1)],
  ['人物注釈なしでの反応',bg.v8.positive+' / 150 枚',bg.v9.positive+' / 150 枚']
 ]
 const result=v9.F1>=.80?'今回の測定で目標の80%に到達しました。':'目標の80%まであと'+((.8-v9.F1)*100).toFixed(2)+'ポイントです。'
 const point=x=>(x>0?'+':'')+(100*x).toFixed(2)
 return `<section id="research" hidden>
 <div class="evidence"><div class="eyebrow">V8　/　V9　　 COCO TRAIN2017</div>
 <h1>同じ300枚で人物検出を比較</h1>
 <div class="findings"><div>v8 の F1<strong>${pct(v8.F1)}</strong></div><div>v9 の F1<strong>${pct(v9.F1)}</strong></div><div>差（ポイント）<strong>${point(deltaF1)}</strong></div></div>
 <p>過去の学習・調整・評価に使っていない写真に、立位に近い人物が${v9.n}人写っています。${result}</p>
 <table><thead><tr><th>指標</th><th>v8</th><th>v9</th></tr></thead><tbody>
 ${rows.map(row=>'<tr>'+row.map(cell=>'<td>'+cell+'</td>').join('')+'</tr>').join('')}
 </tbody></table>
 <p class="note">F1の差の95%区間は${paired95.delta.map(point).join(' ～ ')}ポイントです。両版で同じ写真を復元抽出して1万回計算しました。</p></div>
 <div class="evidence"><div class="eyebrow">METHOD　/　4 VIEWS</div>
 <h2>同じ重みで4回探す</h2>
 <p>元の画像、左右に約4.8度傾けた画像、暗いところを明るくした画像に同じ検出器を使います。見つけた枠を元の位置に戻し、重なる枠のスコアを二乗平均平方根でまとめます。</p>
 <p>v8では2回、v9では4回画像を調べるので、処理時間が延びます。動画を一時停止して、同じフレームで枠とマスクを比べてみてください。</p></div>
 <div class="evidence"><div class="eyebrow">PROTOCOL　/　IoU 0.50</div>
 <h2>評価の範囲</h2>
 <p>全身の高さが75画素以上で、肩・腰・足首が確認できる立位に近い人物が対象です。標準設定で検出した枠を、重なりの指標であるIoUが0.50以上の正解枠と一対一で対応付けます。除外枠とのみ0.50以上重なった検出は数えません。</p>
 <p>別の150枚では人物の注釈がない写真への反応を数えました。これはF1に含めません。今回は人物検出のみの比較で、マスクの精度は測っていません。</p></div>
 </section>`
}
function make9({pages,scenes,gallery}) {
 const weights=fs.readFileSync('release/vision-3k-v9.bin'),code=read('release/tiny-vision-3k-v9.js')
 const before=fs.readFileSync('release/vision-3k-v8.bin')
 const freeze=read('results/eval9/freeze.json'),locked=JSON.parse(freeze)
 const summary=JSON.parse(read('results/eval9/summary.json'))
 assert.equal(digest(freeze),summary.freezeSha256)
 assert.equal(digest(weights),locked.v9.weights)
 assert.equal(digest(code),locked.v9.code)
 assert.equal(digest(before),locked.v8.weights)
 assert.equal(digest(read('release/tiny-vision-3k-v8.js')),locked.v8.code)
 assert.equal(weights.length,3037)
 assert.equal(before.length,3026)
 const data={pages,scenes,gallery,model:weights.toString('base64'),before:before.subarray(0,-276).toString('base64')}
 // BodyDetector and HumanMask in the v9 bundle are the unmodified v8 classes.
 const engine=code+'\nconst V1={BodyDetector,HumanMask};'
 const template=read('demo/index.html')
 const screen=template.slice(0,template.indexOf('<section id="research"'))
 const end=template.slice(template.indexOf('<section id="classify"'))
 const page=screen.replaceAll('3K v8','3K v9').replace('前回 v7','前回 v8').replace('今回 v8','実験 v9')
  .replace('v7とv8','v8とv9').replaceAll('3,026 B','3,037 B')+report(summary)+end
  .replace('2,254 B','2,265 B').replace('設定9 B','設定20 B').replace('3,026 B','3,037 B').replace('2,628 B','2,750 B')
 const ui=read('demo/app.js').split('const [v7,v8]=bundle.metrics.check8')[0]
  .replaceAll('2132','2254').replace('2,904バイト','3,026バイト')
  .replace('人物の候補を見つけた後に、周囲の色や輪郭を調べて誤検出を減らします。','元の映像と角度や明るさを変えた映像で、計4回人物を探します。')
  .replace('vision-3k-v8.bin','vision-3k-v9.bin')+'\n})()'
 assert(!/bundle\.metrics|2132|v7/.test(ui))
 const html=page.replace('/*CSS*/',()=>read('demo/style.css')).replace('/*ENGINE*/',()=>engine)
  .replace('/*CODE*/',()=>'const bundle='+JSON.stringify(data)+';\n'+ui)
 fs.writeFileSync(pages?'public/v9.html':'release/tiny-vision-3k-v9.html',html)
}
module.exports=make9
