// Run at the project root after bench/rgba.cjs, with RGBA set to its output.
// The two perturbations are independent. One target per photo, no FP metric.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const rows=JSON.parse(fs.readFileSync('results/val8-boxes.json')).slice(0,64)
// Keep the original unversioned v12 replay. Use --v25 for v24 vs v25.
const comparisons={
 '--v11':['v11wide','v11plus'],'--v12':['v11plus','v12'],
 '--v13':['v12','v13'],'--v14':['v13','v14'],'--v15':['v14','v15'],'--v16':['v15','v16'],'--v17':['v16','v17'],'--v18':['v17','v18'],'--v19':['v18','v19'],'--v20':['v19','v20'],'--v21':['v20','v21'],
 '--v21support':['v20','v21support'],'--v22':['v21','v22'],'--v22support':['v21support','v22support'],'--v23':['v22','v23'],'--v24':['v23','v24'],'--v25':['v24','v25'],
 '--v141.2':['v131.2','v141.2']
}
const flags=process.argv.slice(2).filter(arg=>arg.startsWith('--'))
if(isMainThread)assert.ok(flags.length<=1&&flags.every(flag=>Object.hasOwn(comparisons,flag)),'Unknown or conflicting version flags')
const versions=isMainThread?comparisons[flags[0]||'--v12']:workerData.versions
const cases=['crop','bar']
assert.equal(rows.length,64)
assert.ok(process.env.RGBA,'Set RGBA to the folder of decoded val8 photos')

if(isMainThread){
 const start=performance.now(),results=[]
 const parallel=process.argv.slice(2).find(arg=>!arg.startsWith('--'))
 const jobs=Math.max(1,Math.min(3,Math.trunc(Number(parallel))||1))
 for(let j=0;j<jobs;j++){
  const worker=new Worker(__filename,{workerData:{j,jobs,versions}})
  worker.on('message',row=>{
   results.push(row)
   if(results.length%8===0)console.error(results.length,'of',rows.length,'photos',Math.round((performance.now()-start)/1000),'s')
  })
  worker.on('exit',code=>assert.equal(code,0))
 }
 process.on('beforeExit',()=>{
  assert.equal(results.length,rows.length)
  const summary={}
  for(const k of cases){
   const hits=results.map(row=>row[k].map(u=>u>=.5))
   const count=f=>hits.filter(f).length
   summary[k]={[versions[0]]:count(([a])=>a),[versions[1]]:count(([,b])=>b),
    gained:count(([a,b])=>!a&&b),lost:count(([a,b])=>a&&!b)}
  }
  results.sort((a,b)=>a.index-b.index)
  console.log(JSON.stringify({versions,images:results.length,summary,results},null,2))
 })
}else{
 const load=require(path.resolve('eval/model.cjs'))
 // Reuse recorded IoUs only for matching presets, images and transforms.
 const reuse=['v13','v14','v15','v16','v17','v18','v19','v20','v21','v21support','v22','v22support','v23','v24','v25'].includes(versions[1])
 const previous=reuse?JSON.parse(fs.readFileSync('results/visibility'+versions[0].slice(1)+'.json')):null
 if(previous){
   assert.deepEqual(previous.versions,comparisons['--'+versions[0]])
   assert.equal(previous.results.length,rows.length)
 }
 const models=versions.map((name,i)=>!i&&previous?null:load(name))
 const iou=Function(fs.readFileSync('person/grid.js','utf8')+';return iou')()
 const gray=Buffer.from([128,128,128,255])
 const edge=v=>Math.ceil(v-.5) // pixel centres in [low,high)
 for(let index=workerData.j;index<rows.length;index+=workerData.jobs){
  const {key,width:W,height:H,gt}=rows[index]
  const [x,y,w,h]=gt.reduce((a,b)=>b[3]>a[3]?b:a)
  const rgba=fs.readFileSync(path.join(process.env.RGBA,key+'.rgba'))
  assert.equal(rgba.length,4*W*H)
  function score(p,height,target,kind){
   return models.map((m,i)=>{
    if(!m){
     const baseline=previous.results[index]
     assert.equal(baseline.key,key)
     assert.equal(baseline.bottom,bottom)
     return baseline[kind][1]
    }
    const {source,options}=load.preset(versions[i])
    const boxes=m.run(p,W,height,['v13','v14','v15','v16','v17','v18','v19','v20','v21','v22','v23','v24','v25'].includes(source)?options:{...options,masks:false})
    return Math.max(0,...boxes.map(b=>iou(b,target)))
   })
  }
  const bottom=Math.min(H,Math.round(y+.7*h))
  const crop=score(rgba.subarray(0,4*W*bottom),bottom,{x,y,w,h:bottom-y},'crop')
  const left=Math.max(0,edge(x)),right=Math.min(W,edge(x+w))
  for(let r=Math.max(0,edge(y+.375*h));r<Math.min(H,edge(y+.625*h));r++)
   rgba.fill(gray,4*(r*W+left),4*(r*W+right))
  const bar=score(rgba,H,{x,y,w,h},'bar')
  parentPort.postMessage({index,key,bottom,crop,bar})
 }
}
