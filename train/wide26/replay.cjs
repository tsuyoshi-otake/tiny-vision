// Development only. The frozen evaluation always runs the detector on pixels.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {digest}=require('./trace.cjs')
const {DIM}=require('./features.cjs')
const {pack,unpack,rank,select}=require('./detector.cjs')
const {score,paired,dual}=require('./eval.cjs')
// A replay is pinned to the frozen experiment. Changing a transform, head
// or proposal limit requires a new matching cache and coverage record.
const reference=require('./results/coverage.json')
function load(folder,row,c){
 const buf=fs.readFileSync(path.join(folder,row.id+'.bin')),off=buf.indexOf(10)+1
 const {id,hash,mask,boxes}=JSON.parse(buf.toString('utf8',0,off))
 assert(id===row.id&&mask===c.mask&&hash===digest(c.head))
 const branch=reference.settings.ratio.indexOf(c.ratio/100)
 assert.equal(reference.headHashes[branch],hash,'Wrong head for the requested ratio')
 assert.equal(reference.settings.limit,c.limit)
 assert.equal(reference.settings.cap,c.cap)
 assert.deepEqual(reference.viewTable,c.table)
 const x=new Float32Array(buf.buffer.slice(buf.byteOffset+off,buf.byteOffset+buf.length))
 assert.equal(x.length,boxes.length*DIM)
 const rows=boxes.map(([x0,y,w,h,score,source],i)=>({
  b:{x:x0,y,w,h,score},source,x:x.subarray(i*DIM,i*DIM+DIM)
 }))
 const orig=i=>rows.filter(r=>r.source===i&&r.b.score>=.7).map(r=>r.b)
 const base=orig(0)
 return {row,ranked:rank(rows,c),base,second:dual(base,orig(1))}
}
function* grid(){
 for(const threshold of [25,30,35,40,45,50,55,60,65,70,80])
 for(const nms of [35,43,50])
 for(const blend of [0,80])
 for(const [boost,protect] of [[75,255],[100,255],[140,255],[100,35],[100,50]])
  yield {threshold,nms,blend,boost,protect}
}
function summary(counts){
 let tp=0,fp=0,n=0,bgFP=0
 for(const a of counts){tp+=a.tp;fp+=a.fp;n+=a.people;bgFP+=a.bgFP}
 return {tp,fp,bgFP,f1:2*tp/(tp+n+fp)}
}
function tune(images,c){
 const base=images.map(t=>score(t.row,t.base))
 const second=images.map(t=>score(t.row,t.second))
 const budget=summary(base).bgFP
 const evaluate=cfg=>images.map(t=>score(t.row,select(t.ranked,cfg)))
 const choices=[]
 for(const opts of grid()){
  const cfg={...c,...opts}
  const out=summary(evaluate(cfg))
  choices.push({opts,...out})
 }
 choices.sort((a,b)=>b.f1-a.f1||a.bgFP-b.bgFP)
 const allowed=choices.filter(v=>v.bgFP<=budget)
 assert(allowed.length,'No ranking setting met the background limit')
 const best=allowed[0]
 // Include an active recovery point even if the F1 optimum abstains.
 const need=summary(base).tp+10
 const recovery=choices.find(v=>v.tp>=need)
 const config={ratio:c.ratio,mask:c.mask,...best.opts}
 const counts=evaluate({...c,...config})
 return {tested:choices.length,budget,bestUnconstrained:choices[0],
  recovery:recovery?{config:{ratio:c.ratio,mask:c.mask,...recovery.opts},
   metrics:paired(base,evaluate({...c,...recovery.opts}))}:null,
  bestProtected:allowed.find(v=>v.opts.protect!==255)??null,config,
  minHeight32:paired(base,second),selected:paired(base,counts)}
}
module.exports={load,tune}
if(require.main===module){
 const [file,folder,head,scorer,ratio='74',mask='127']=process.argv.slice(2)
 const cfg=unpack(pack(fs.readFileSync(head),fs.readFileSync(scorer),{ratio:+ratio,mask:+mask}))
 const rows=JSON.parse(fs.readFileSync(file))
 assert(rows.length===617&&rows.reduce((n,r)=>n+r.gt.length,0)===1819,'Expected the dev11 manifest')
 const images=rows.map(r=>load(folder,r,cfg))
 console.log(JSON.stringify(tune(images,cfg),null,2))
}
