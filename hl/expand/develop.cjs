'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const {createHash}=require('node:crypto'),assert=require('node:assert/strict')
const {createExpanded,finish,schedule,iou}=require('./expand.cjs')
const [source,work,mode='dev',custom='{}']=process.argv.slice(2)
const inputs=fs.readFileSync(path.join(source,'labels.json'))
assert.equal(createHash('sha256').update(inputs).digest('hex'),'ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076')
const labels=JSON.parse(inputs).filter((_,i)=>i%10===0)
const load=f=>JSON.parse(fs.readFileSync(path.join(work,f)))
const save=(f,v)=>fs.writeFileSync(path.join(work,f),JSON.stringify(v,null,2)+'\n')
function match(b,[x,y,w,h]){
 const a=Math.max(0,Math.min(b.x+b.w,x+w)-Math.max(b.x,x))*Math.max(0,Math.min(b.y+b.h,y+h)-Math.max(b.y,y))
 return a/(b.w*b.h+w*h-a)
}
const people=labels.reduce((s,g)=>s+g.gt.length,0)
function score(frames){
 const scores=[]
 for(const [i,boxes] of frames.entries()){
  const g=labels[i],left=g.gt.slice()
  for(const b of boxes){
   let index=-1,best=.5
   left.forEach((q,j)=>{const z=match(b,q);if(z>=best){best=z;index=j}})
   if(index!==-1){left.splice(index,1);scores.push([b.score,1])}
   else if(!g.ignore.some(q=>match(b,q)>=.5))scores.push([b.score,0])
  }
 }
 return scores.sort((a,b)=>b[0]-a[0])
}
function report(tp,fp){return {tp,fp,fn:people-tp,f1:2*tp/(people+tp+fp),precision:tp/(tp+fp),recall:tp/people}}
function summary(frames){
 const s=score(frames),tp=s.reduce((n,v)=>n+v[1],0)
 return report(tp,s.length-tp)
}
async function detect(collect){
 sharp.cache(false);sharp.concurrency(1)
 const cfg={...schedule,...JSON.parse(custom)}
 const engine=createExpanded({collect,cfg,binary:process.argv[6]}),frames=[],sums={}
 try{
  for(const g of labels){
   const p=await sharp(path.join(source,'data',String(g.id).padStart(12,'0')+'.jpg')).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   const t=process.hrtime.bigint()
   const boxes=await engine.run(p,g.width,g.height)
   for(const [k,v] of Object.entries({...engine.lastStats,totalNs:Number(process.hrtime.bigint()-t)}))sums[k]=(sums[k]||0)+v
   frames.push(boxes)
  }
 }finally{await engine.close()}
 console.error(Object.fromEntries(Object.entries(sums).map(([k,v])=>[k,+(v/frames.length/(k.endsWith('Ns')?1e6:1)).toFixed(3)])))
 return frames
}
async function main(){
 if(mode==='search')return search()
 if(mode==='support')return support()
 let frames=await detect(mode==='dev'||mode==='variant')
 if(mode==='variant'){
  const {chosen:c,gate}=require('./results/prior-search.json')
  frames=frames.map((r,i)=>finish(r.filter(b=>b.score>=gate),c,labels[i].width,labels[i].height))
 }
 if(mode==='dev'){
  fs.writeFileSync(path.join(work,'frames.json'),JSON.stringify(frames))
  return
 }
 const actual=summary(frames)
 const result={images:frames.length,people,...actual,digest:createHash('sha256').update(JSON.stringify(frames)).digest('hex')}
 if(mode==='check'){
  const c=require('./calibration.json')
  const prior=load('frames.json').map((r,i)=>finish(r.filter(b=>b.score>=c.gate),c,labels[i].width,labels[i].height))
  assert.deepEqual(frames,prior)
 }
 console.log(JSON.stringify(result,null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
function search(){
 const frames=load('frames.json'),counts=[]
 // Explore operating points only on train2017 development photos.
 // Pool neighbouring thresholds to avoid unstable single-score optima.
 let configs=0
 for(const q of [0,.6,1.2,1.8])for(const loc of [0,.45,.85,1.2])
 for(const nms of [.32,.38,.44,.5])for(const gain of [0,.16,.32,.48,.64,.8])
 for(const prior of [0,.25,.5]){
  const config={q,loc,nms,gain,prior,cut:-3}
  const matches=score(frames.map((r,i)=>finish(r,config,labels[i].width,labels[i].height)))
  let tp=0,fp=0
  const trials=[]
  for(let j=10,k=0;j>=-56;j--){
   const cut=j/20
   while(k<matches.length&&matches[k][0]>=cut){if(matches[k][1])tp++;else fp++;k++}
   trials.push({cut,...report(tp,fp)})
  }
  configs++
  for(let j=2;j<trials.length-2;j++){
   const r=trials[j]
   if(r.tp<=301)continue
   const smooth=trials.slice(j-2,j+3).reduce((s,x)=>s+x.f1,0)/5
   counts.push({...config,...r,smooth,objective:smooth+.02*r.recall})
  }
 }
 counts.sort((a,b)=>b.objective-a.objective)
 const best=counts[0]
 const chosen=counts.find(r=>r.tp>=330&&r.smooth>=best.smooth-.003)||best
 const {q,loc,nms,gain,prior,cut}=chosen
 const c={q,loc,nms,gain,prior,cut}
 const survivors=list=>list.map((r,i)=>finish(r,c,labels[i].width,labels[i].height))
 const output=survivors(frames)
 assert.deepEqual(summary(output),report(chosen.tp,chosen.fp))
 let gate=-4.6,remaining=0
 for(let j=-46;j<=-10;j++){
  const subset=frames.map(r=>r.filter(b=>b.score>=j/10))
  if(JSON.stringify(survivors(subset))!==JSON.stringify(output))break
  gate=j/10;remaining=subset.reduce((s,v)=>s+v.length,0)
 }
 const all=frames.reduce((s,r)=>s+r.length,0)
 save('calibration.json',{...c,gate})
 save('search.json',{images:frames.length,people,configs,thresholds:67,all,remaining,gate,chosen,best,
  noVerifier:counts.find(r=>!r.gain&&!r.loc),nearby:counts.slice(0,12)})
 console.log({gate,all,remaining,chosen,best})
}
function support(){
 const frames=load('frames.json'),c=load('calibration.json')
 const base=frames.map((f,i)=>context(finish(f.filter(b=>b.score>=c.gate),{...c,cut:-3},labels[i].width,labels[i].height)))
 const list=[]
 for(const scene of [0,.2,.4,.6,.8])for(const row of [0,.3,.6,.9,1.2,1.5]){
  const trials=[]
  for(let j=-32;j<=4;j++){
   const limit=j/20
   trials.push({scene,row,limit,...summary(base.map(r=>supported(r,{scene,row,limit})))})
  }
  for(let i=2;i<trials.length-2;i++){
   const m=trials[i]
   const smooth=trials.slice(i-2,i+3).reduce((s,t)=>s+t.f1,0)/5
   list.push({...m,smooth,objective:smooth+.02*m.recall})
  }
 }
 list.sort((a,b)=>b.objective-a.objective)
 const chosen=list[0],{scene,row,limit}=chosen
 save('context.json',{combinations:30,thresholds:37,chosen,plain:list.find(a=>!a.scene&&!a.row),top:list.slice(0,6)})
 save('deploy.json',{...c,scene,row,limit})
 console.log(chosen)
}

// Give a weak detection additional support when other people of comparable
// size line up in the same part of the scene. Score only after suppression.
function context(boxes){
 return boxes.map(b=>{
  let scene=0,row=0
  for(const q of boxes){
   if(q===b)continue
   const p=1/(1+Math.exp(-1.6*q.score))
   const dy=Math.abs(q.y+.3*q.h-b.y-.3*b.h)/Math.max(q.h,b.h)
   const s=Math.abs(Math.log(q.h/b.h))
   scene=Math.max(scene,p)
   if(iou(q,b)<.18)row=Math.max(row,p*Math.exp(-1.6*dy-1.25*s))
  }
  return {b,scene,row}
 })
}
function supported(r,c){
 const hits=[]
 for(const {b,scene,row} of r){
  const score=b.score+c.scene*scene+c.row*row
  if(score>=c.limit)hits.push({...b,score})
 }
 return hits.sort((a,b)=>b.score-a.score)
}
