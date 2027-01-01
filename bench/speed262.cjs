// node bench/speed262.cjs [repeats=3] > results/speed26.2.json
// Time decoded RGBA to boxes. Historical v26.1 helper startup is included,
// along with v26.2 worker startup in the separate fresh-pool measurement.
'use strict'
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),sharp=require('sharp')
const assert=require('node:assert/strict')
const Old=require('../release/tiny-vision-5k-v26.1.js'),Model=require('..')
const {helper}=require('./speed261.cjs')
const {createPool}=require('../photo-pool.cjs')
const {measure}=require('./work261.cjs')
const bytes=fs.readFileSync(path.join(__dirname,'../release/vision-5k-v26.bin'))
const round=n=>Math.round(n*100)/100
const mean=xs=>round(xs.reduce((a,b)=>a+b,0)/xs.length)
const repeats=Number(process.argv[2]??3)
assert(Number.isSafeInteger(repeats)&&repeats>0)
const old=new Old(bytes),errors=[]
assert(old.kernels&&new Model(bytes).kernels)
const pool=threads=>createPool(bytes,{threads,onError:e=>errors.push(e.message)})
const warm4=pool(4),warm8=pool(8)
async function previous(args){
 const tasks=[]
 const boxes=await old.runPhoto(...args,i=>{
  const task=helper(bytes,args,i)
  tasks.push(task)
  return task
 })
 await Promise.all(tasks)
 assert.equal(tasks.length,2)
 return boxes
}
const runners={v261:previous,warm4:args=>warm4.run(...args),warm8:args=>warm8.run(...args)}
function aggregate(rows){
 const means=field=>Object.fromEntries(Object.keys(rows[0][field]).map(key=>
  [key,mean(rows.flatMap(row=>row[field][key]))]))
 const work={}
 for(const version of ['v261','v262']){
  work[version]={}
  for(const k of ['scans','cells','products','headPatches'])
   work[version][k]=rows.reduce((sum,row)=>sum+row.work[version][k],0)
 }
 return {images:rows.length,meanMs:means('ms'),meanCpuMs:means('cpuMs'),work}
}
// Instrument the shipped function without adding counters to timed code.
function counted(version){
 const src=fs.readFileSync(path.join(__dirname,'../release/tiny-vision-5k-'+version+'.js'),'utf8')
 const signature=/function headPatch\([^\n]+\)\{/
 assert(signature.test(src))
 let calls=0
 const T=Function('module','count',src.replace(signature,'$&count();')+';return TinyVision')(undefined,()=>calls++)
 return async args=>{
  calls=0
  const result=await measure(T,bytes,args,{},true)
  assert(calls>0)
  return {...result,headPatches:calls}
 }
}
async function main(){
 const images=[],rows=[],reference=[]
 for(const width of [640,960])for(const name of ['station','qfront','crossing','rain']){
  const file=path.join(__dirname,'../samples/'+name+'.webp')
  const {data,info:{height}}=await sharp(file).resize({width}).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  assert(width*height>=128000)
  images.push([data,width,height])
  const fields=()=>({v261:[],warm4:[],warm8:[],fresh8:[]})
  rows.push({name,width,height,ms:fields(),cpuMs:fields()})
 }
 for(const run of Object.values(runners))await run(images[0])
 for(let trial=0;trial<repeats;trial++)for(const [i,args] of images.entries()){
  const row=rows[i],modes=Object.keys(runners)
  if(!trial)modes.push('fresh8')
  for(let k=0;k<modes.length;k++){
   const key=modes[(trial+i+k)%modes.length]
   // Same initial state as the UI after the model loads. No helpers
   // exist in a fresh pool until detection asks for them.
   const fresh=key==='fresh8'?pool(8):null
   try{
    const cpu=process.cpuUsage(),start=performance.now()
    const boxes=await (fresh?fresh.run(...args):runners[key](args))
    const elapsed=performance.now()-start,{user,system}=process.cpuUsage(cpu)
    row.ms[key].push(round(elapsed))
    row.cpuMs[key].push(round((user+system)/1000))
    reference[i]??=boxes
    assert.deepEqual(boxes,reference[i],row.name+' '+row.width+' '+key)
    assert.deepEqual(errors,[])
   }finally{await fresh?.close()}
  }
  console.error(trial+1,row.name,row.width,JSON.stringify(row.ms))
 }
 await Promise.all([warm4.close(),warm8.close()])
 // Complete, instrumented replays after timing. Count every lane.
 const replay={v261:counted('v26.1'),v262:counted('v26.2')}
 for(const [i,args] of images.entries()){
  const row=rows[i]
  row.detections=reference[i].length
  row.work={}
  for(const [key,count] of Object.entries(replay)){
   const {boxes,...work}=await count(args)
   assert.deepEqual(boxes,reference[i])
   row.work[key]=work
  }
  assert(row.work.v262.products<row.work.v261.products)
 }
 const environment={node:process.version,sharp:sharp.versions.sharp,cpu:os.cpus()[0].model.trim(),
  availableParallelism:os.availableParallelism(),platform:process.platform,arch:process.arch}
 const settings={weights:bytes.length,repeats,freshPoolRepeats:1,warmup:'station 640 once per persistent runner',
  v261:'parallel, two new helpers per photo',warm4:'v26.2 up to 4 lanes',warm8:'v26.2 up to 8 lanes',
  fresh8:'v26.2 up to 8 lanes, new pool per photo'}
 const byWidth=[640,960].map(width=>({width,...aggregate(rows.filter(row=>row.width===width))}))
 console.log(JSON.stringify({environment,settings,all:aggregate(rows),byWidth,rows},null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>Promise.all([warm4.close(),warm8.close()]))
