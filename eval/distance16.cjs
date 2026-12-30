// Recompute both v16 additions from original pixels. Share the unchanged
// v13 boxes and the outputs of the two v15 grids across four scoring rules.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const {createHash}=require('node:crypto')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const read=f=>fs.readFileSync(f,'utf8'),truth=JSON.parse(read('results/pose11-boxes.json'))
const tags=['baseline','head','group','both'],splits=['val8','check8','bgtest8']
const src=read('release/tiny-vision-5k-v16.js')
const {TinyVision,iou,replay}=Function('module',src+
 '\nreturn {TinyVision,iou,replay(model,p,w,h,boxes,mode){'+
 'const scan=scanPyramid,raw=scan(model.grids,p,w,h,model.config);'+
 'scanPyramid=()=>raw;try{return mode.map(([head,group])=>{'+
 'model.config[18]=head;model.config[21]=group;'+
 'return scaleAdditions(model,p,w,h,boxes).filter(b=>b.score>=.7)})'+
 '}finally{scanPyramid=scan}}}')()
const asArray=b=>Array.isArray(b)?b:[b.x,b.y,b.w,b.h,b.score]
const xywh=([x,y,w,h,score])=>({x,y,w,h,score})
function measure(boxes,r){
 const gt=r.gt.map(xywh),other=r.ignore.map(xywh),hits=new Set()
 let fp=0,ignored=0
 for(const b of boxes){
  let high=.5,match=-1
  gt.forEach((g,i)=>{
   const u=iou(b,g)
   if(!hits.has(i)&&u>=high){match=i;high=u}
  })
  if(match>=0)hits.add(match)
  else if(other.some(g=>iou(b,g)>=.5))ignored++
  else fp++
 }
 const group=truth.groups.map((_,j)=>[...hits].filter(i=>r.gt[i][4]&(1<<j)).length)
 return [hits.size,fp,gt.length-hits.size,ignored,...group]
}
async function run({index,jobs}){
 const sharp=require('sharp')
 sharp.cache(false);sharp.concurrency(1)
 const model=new TinyVision(new Uint8Array(fs.readFileSync('release/vision-5k-v16.bin')))
 const head=model.config[18],group=model.config[21],modes=[[0,0],[head,0],[0,group],[head,group]]
 for(const split of splits){
  const data=read('corpus/'+split+'.csv').trim().split(/\r?\n/).slice(1)
  const [base,old,current]=['v13','v15','v16'].map(v=>JSON.parse(read('results/'+v+'-'+split+'.json')).rows)
  for(let i=index;i<data.length;i+=jobs){
   const [id,sha]=data[i].split(','),name=id.padStart(12,'0'),r=truth[split][i]
   assert.equal(r.id,+id)
   for(const doc of [base,old,current])assert.equal(doc[i].key||doc[i].id,split==='bgtest8'?+id:split+name)
   const image=fs.readFileSync(path.join(process.env.PEOPLE_ROOT,split,name+'.jpg'))
   assert.equal(createHash('sha256').update(image).digest('hex'),sha)
   const {data:p,info:{width:w,height:h}}=await sharp(image).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   assert.equal(h,r.height)
   const boxes=base[i].boxes.map(b=>xywh(asArray(b)))
   const predictions=replay(model,p,w,h,boxes,modes)
   assert.deepEqual(predictions[0].map(asArray),old[i].boxes.map(asArray),split+' '+id+' v15')
   assert.deepEqual(predictions[3].map(asArray),current[i].boxes.map(asArray),split+' '+id+' v16')
   parentPort.postMessage({split,i,counts:predictions.map(b=>measure(b,r))})
  }
 }
}
if(!isMainThread)run(workerData).catch(e=>{console.error(e);process.exitCode=1})
else{
 const jobs=Number(process.argv[2]||1)
 assert.ok(Number.isInteger(jobs)&&jobs>=1&&jobs<=8&&process.env.PEOPLE_ROOT)
 const results=Object.fromEntries(splits.map(s=>[s,new Map()]))
 for(let index=0;index<jobs;index++){
  const worker=new Worker(__filename,{workerData:{index,jobs}})
  worker.on('message',({split,i,counts})=>{
   results[split].set(i,counts)
   if(results[split].size%50===0)console.error(split,results[split].size)
  })
  worker.on('exit',code=>assert.equal(code,0))
 }
 process.on('beforeExit',()=>{
  console.log(['split','setting','images','TP','FP','FN','ignored',...truth.groups,'F1_pct'].join(','))
  for(const s of [...splits,'val8+check8']){
   const rows=s.split('+').flatMap(split=>{
    assert.equal(results[split].size,truth[split].length)
    return [...results[split].values()]
   })
   for(const [i,tag] of tags.entries()){
    const sums=rows.map(r=>r[i]).reduce((a,b)=>a.map((x,j)=>x+b[j]))
    const [tp,fp,fn]=sums
    console.log([s,tag,rows.length,...sums,tp+fn?(200*tp/(2*tp+fp+fn)).toFixed(4):''].join(','))
   }
  }
 })
}
