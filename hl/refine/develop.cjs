// Deterministic photo-level tuning and independent replay on train2017 development.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),sharp=require('sharp')
const {createRefined,finish}=require('./refine.cjs')
const {createHybrid}=require('../hybrid/hybrid.cjs')
const [source,work,step='collect']=process.argv.slice(2)
const read=f=>fs.readFileSync(path.join(work,f))
const raw=fs.readFileSync(path.join(source,'labels.json'))
assert.equal(createHash('sha256').update(raw).digest('hex'),'ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076')
const labels=JSON.parse(raw).filter((_,i)=>i%10===0)
const people=labels.reduce((n,g)=>n+g.gt.length,0)
function iou(b,[x,y,w,h]){
 const i=Math.max(0,Math.min(b.x+b.w,x+w)-Math.max(b.x,x))*Math.max(0,Math.min(b.y+b.h,y+h)-Math.max(b.y,y))
 return i/(b.w*b.h+w*h-i)
}
function evaluate(frames){
 let tp=0,fp=0,ignored=0
 for(const [i,boxes] of frames.entries()){
  const g=labels[i],left=g.gt.slice()
  for(const b of boxes){
   let index=-1,best=.5
   left.forEach((q,j)=>{const z=iou(b,q);if(z>=best){best=z;index=j}})
   if(index!==-1){left.splice(index,1);tp++}
   else if(g.ignore.some(q=>iou(b,q)>=.5))ignored++
   else fp++
  }
 }
 return {tp,fp,fn:people-tp,ignored,f1:2*tp/(people+tp+fp),precision:tp/(tp+fp),recall:tp/people}
}
async function predict(mode){
 const engine=mode==='prior'?createHybrid({mode:'local'}):createRefined({collect:mode==='collect'})
 const frames=[]
 let ms=0,verified=0,extraMs=0
 try{
  for(const g of labels){
   const file=path.join(source,'data',String(g.id).padStart(12,'0')+'.jpg')
   const p=await sharp(file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   const t=performance.now()
   const boxes=await engine.run(p,g.width,g.height)
   ms+=performance.now()-t
   for(const b of boxes)delete b.features
   frames.push(boxes)
   verified+=engine.lastStats.verified||0;extraMs+=(engine.lastStats.verifierNs||0)/1e6
  }
 }finally{await engine.close()}
 console.error(mode,frames.length,verified,'ms',ms/frames.length,extraMs/frames.length)
 return frames
}
function search(){
 const input=JSON.parse(read('frames.json'))
 const prior=require('../hybrid/results/development.json').local
 const curves=[]
 for(const mix of [0,.5,.8,1])for(const gain of [0,.12,.24,.36,.5,.7])for(const loc of [0,.4,.8,1.2])
 for(const nms of [.34,.4,.46,.5]){
  const cfg={mix,gain,loc,nms,cut:-3}
  const all=input.map((f,i)=>finish(f,cfg,labels[i].width,labels[i].height))
  const trials=[]
  for(let t=-50;t<=10;t++){
   const cut=t/20
   trials.push({cut,...evaluate(all.map(a=>a.filter(b=>b.score>=cut)))})
  }
  for(let j=2;j<trials.length-2;j++){
   const avg=key=>trials.slice(j-2,j+3).reduce((s,row)=>s+row[key],0)/5
   const best=trials[j]
   if(best.tp<prior.tp-5||best.fp>=prior.fp)continue
   const smooth=avg('f1'),fpMean=avg('fp')
   curves.push({...cfg,...best,smooth,fpMean,objective:smooth-.00025*fpMean})
  }
 }
 curves.sort((a,b)=>b.objective-a.objective)
 const eligible=curves.filter(c=>c.tp>=prior.tp&&c.fp<=prior.fp*.85)
 const chosen=eligible[0]||curves[0]
 const {mix,gain,loc,nms,cut}=chosen
 const summary={people,configurations:4*6*4*4,thresholds:61,prior,chosen,
   withExtraOnly:curves.find(c=>c.gain===0&&c.loc===0&&c.mix>0),
   withCNNOnly:curves.find(c=>c.mix===0&&(c.gain>0||c.loc>0)),top:curves.slice(0,12)}
 fs.writeFileSync(path.join(work,'search.json'),JSON.stringify(summary,null,2)+'\n')
 fs.writeFileSync(path.join(work,'calibration.json'),JSON.stringify({mix,gain,loc,nms,cut})+'\n')
 console.log(summary.chosen,summary.withExtraOnly,summary.withCNNOnly)
}
async function main(){
 sharp.cache(false);sharp.concurrency(1)
 if(step==='search')return search()
 if(step==='collect'){
  const frames=await predict(step)
  fs.writeFileSync(path.join(work,'frames.json'),JSON.stringify(frames))
  return
 }
 assert.equal(step,'verify')
 const baseline=evaluate(await predict('prior'))
 const records=await predict('test')
 const refined=evaluate(records)
 const config=JSON.parse(read('search.json'))
 for(const k of ['tp','fp','fn','ignored','f1']){
  assert.equal(baseline[k],config.prior[k])
  assert.equal(refined[k],config.chosen[k])
 }
 const digest=createHash('sha256').update(JSON.stringify(records)).digest('hex')
 console.log(JSON.stringify({images:labels.length,people,baseline,refined,digest},null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
