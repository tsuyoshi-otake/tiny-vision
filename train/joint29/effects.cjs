// Post-evaluation diagnostics only. Disable one or both residuals in memory.
// The auxiliary projection, candidate scorer and every decision are fixed.
'use strict'
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {ledger}=require('../tail27/eval.cjs')
const {decode,score,paired}=require('../wide26/eval.cjs')
const {digest}=require('../wide26/trace.cjs')
const {createGrid}=require('./grid.cjs')
const {unpack,prepare,select}=require('./detector.cjs')
const {hits}=require('./eval.cjs')
const file=fs.readFileSync(path.join(__dirname,'vision-joint.bin')),c=unpack(file)
const splits=['val8','check8']
function models(body){
 // ASCII '@' = 64 and 64^11 is divisible by 2^64. This makes every
 // generated residual zero. Also clear the 8 B5 bias deltas.
 const noB5=Buffer.from(body).fill(64,0,48).fill(0,56,64)
 const noMain=Buffer.from(body).fill(0,64,94)
 const nets={bothOff:createGrid(body,true),noB5:createGrid(noB5),
             noMain:createGrid(noMain),joint:createGrid(body)}
 const b=name=>nets[name].model.grids[1]
 assert.deepEqual(b('noB5').conv[4].weights,b('bothOff').conv[4].weights)
 assert.deepEqual(b('noB5').conv[4].bias,b('bothOff').conv[4].bias)
 assert.deepEqual(b('noMain').head,b('bothOff').head)
 assert.deepEqual(b('noMain').bias,b('bothOff').bias)
 return nets
}
async function run(rows){
 const sharp=require('sharp')
 sharp.cache(false);sharp.concurrency(1)
 const nets=models(c.body),records=[]
 for(const row of rows){
  const {data,width:w,height:h}=await decode(row,sharp)
  const result={split:row.split}
  for(const [name,net] of Object.entries(nets)){
   const prepared=prepare(net.run(data,w,h),w,h,c)
   const boxes=select(prepared,c),counts=score(row,boxes)
   result[name]={counts,matches:hits(row,boxes,counts)}
  }
  records.push(result)
 }
 return records
}
function compare(records){
 const after=records.map(r=>r.joint.counts)
 const controls={}
 let joint
 for(const name of ['bothOff','noB5','noMain']){
  const pair=paired(records.map(r=>r[name].counts),after)
  joint=pair.candidate
  let kept=0
  for(const r of records)for(const id of r.joint.matches)kept+=r[name].matches.has(id)
  const {tp,fp,fn,f1,smallWideTP}=pair.baseline
  controls[name]={tp,fp,fn,f1,smallWideTP,jointMinusControlPoints:pair.deltaF1Points,
    paired95Points:pair.paired95Points,kept,new:joint.tp-kept,lost:tp-kept}
 }
 const {tp,fp,fn,f1,smallWideTP}=joint
 return {joint:{tp,fp,fn,f1,smallWideTP},controls}
}
async function main(){
 const [root,j='4']=process.argv.slice(2),jobs=Number(j)
 assert(root&&Number.isInteger(jobs)&&jobs>=1&&jobs<=32)
 const rows=splits.flatMap(s=>ledger(s,path.join(root,s)))
 const groups=await Promise.all(Array.from({length:jobs},(_,i)=>new Promise((resolve,reject)=>{
  const piece=rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs))
  const w=new Worker(__filename,{workerData:piece})
  w.once('message',resolve).once('error',reject)
  w.once('exit',code=>reject(Error('worker exited without result '+code)))
 })))
 const records=groups.flat(),ref=require('./results/combined.json')
 assert.equal(ref.settings.sha256,digest(file))
 const results={sha256:digest(file),draws:10000,seed:2601}
 for(const split of [...splits,'combined']){
  const r=compare(split==='combined'?records:records.filter(x=>x.split===split))
  const target=(split==='combined'?ref:ref.splits[split]).candidate
  for(const [k,v] of Object.entries(r.joint))assert.equal(v,target[k])
  results[split]=r
 }
 console.log(JSON.stringify(results,null,2))
}
module.exports={models,compare}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else run(workerData).then(records=>parentPort.postMessage(records))
}
