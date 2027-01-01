// Post-evaluation diagnostic, not a predictor. Upper bound for a perfect
// selection of generated B boxes, holding the preceding detections fixed.
// node train/focus33/capacity.cjs DATA [JOBS]
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {api,digest}=require('../wide26/trace.cjs')
const {score,summarize,decode}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {createGrid}=require('../direct32/grid.cjs')
const {unpack,prepare,primary}=require('./detector.cjs')
const {inputs}=require('./eval.cjs')

// Maximum matching ignores NMS between additions and the score order.
// Each GT and proposal can be counted at most once.
function capacity(gt,boxes){
 const owners=new Map()
 function match(i,seen){
  for(let j=0;j<boxes.length;j++){
   if(seen.has(j)||api.iou(gt[i],boxes[j])<.5)continue
   seen.add(j)
   if(!owners.has(j)||match(owners.get(j),seen)){
    owners.set(j,i)
    return true
   }
  }
  return false
 }
 for(let i=0;i<gt.length;i++)match(i,new Set())
 return owners.size
}
function inspect(row,g,params,c){
 // With the frozen vote=0, neither the prior nor eligibility uses auxiliary
 // views. Discard all learned scores when calculating this upper bound.
 assert.equal(c.vote,0)
 const r=prepare(g,row.width,row.height,[[],[]],params,c)
 const before=primary(r,c),prior=score(row,before),known=hits(row,before,prior)
 const gt=row.gt.filter((_,i)=>!known.has(i)).map(([x,y,w,h])=>({x,y,w,h}))
 const direct=r.ranked.map(t=>t.b)
 const filtered=r.ranked.filter(t=>t.overlap<c.overlap/100&&
  !before.some(a=>api.iou(a,t.b)>=c.nms/100)).map(t=>t.b)
 const eligible=r.base.length>=c.minimum?filtered:[]
 const novel=gt.filter(t=>!g.legacy.some(b=>api.iou(t,b)>=.5))
 const all=capacity(gt,direct),overlapOnly=capacity(gt,filtered),gated=capacity(gt,eligible)
 const newOnly=capacity(novel,eligible)
 assert(newOnly<=gated&&gated<=overlapOnly&&overlapOnly<=all&&all<=gt.length)
 return {split:row.split,prior,all,overlapOnly,gated,newOnly,candidates:eligible.length}
}
function report(rows){
 const {images,people,tp,fp,fn,f1}=summarize(rows.map(r=>r.prior))
 const sum=k=>rows.reduce((a,b)=>a+b[k],0)
 const need=Math.ceil(13*(people+fp)/27)-tp
 const out={images,people,tp,fp,fn,f1,neededAtFixedFP:need,candidates:sum('candidates')}
 for(const k of ['all','overlapOnly','gated','newOnly']){
  const added=sum(k),n=tp+added
  out[k]={added,upperF1:2*n/(people+n+fp)}
 }
 return out
}
async function run(rows,file){
 const sharp=require('sharp')
 sharp.concurrency(1);sharp.cache(false)
 const {body,params,c}=unpack(Buffer.from(file)),grid=createGrid([body])
 const out=[]
 for(const row of rows){
  const {data,width,height}=await decode(row,sharp)
  out.push(inspect(row,grid.run(data,width,height),params,c))
 }
 return out
}
async function main(){
 const [images,j='4']=process.argv.slice(2),jobs=Number(j)
 assert(images&&Number.isInteger(jobs)&&jobs>0&&jobs<=32)
 const file=fs.readFileSync(path.join(__dirname,'vision-focus.bin'))
 const {rows}=inputs({split:'combined',images})
 const groups=await Promise.all(Array.from({length:jobs},(_,i)=>new Promise((resolve,reject)=>{
  const w=new Worker(__filename,{workerData:{file,rows:rows.filter((_,k)=>k%jobs===i)}})
  w.once('message',resolve).once('error',reject).once('exit',code=>{
   if(code)reject(Error('capacity worker exited '+code))
  })
 })))
 const records=groups.flat()
 assert.equal(records.length,500)
 const result={sha256:digest(file),combined:report(records)}
 for(const split of ['val8','check8'])result[split]=report(records.filter(r=>r.split===split))
 console.log(JSON.stringify(result,null,2))
}
module.exports={capacity,inspect,report}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else run(workerData.rows,workerData.file).then(r=>parentPort.postMessage(r))
}
