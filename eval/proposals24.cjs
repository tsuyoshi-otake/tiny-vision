// Diagnostic only. The ordinary v24 run never sees the annotations.
'use strict'
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
const {createHash}=require('node:crypto')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const root=path.resolve(__dirname,'..')
const file=name=>fs.readFileSync(path.join(root,name))
const read=name=>JSON.parse(file('results/'+name+'.json'))
const truth=read('pose11-boxes').val8
const reference=read('v24-val8').rows
const ledger=file('corpus/val8.csv').toString().trim().split(/\r?\n/).slice(1).map(row=>row.split(','))
assert.equal(truth.length,200)
assert.equal(ledger.length,truth.length)
assert.equal(reference.length,truth.length)
const source=file('release/tiny-vision-5k-v24.js').toString()
const bytes=file('release/vision-5k-v24.bin')
const xywh=({x,y,w,h})=>[x,y,w,h]
const rect=([x,y,w,h])=>({x,y,w,h})
const {iou}=Function('module',source+';return {iou}')()

function trace(){
 // Collect outputs of the frozen detector without changing its scan decisions.
 const api=Function('module',source+`
  const scan=scanPyramid,peaks=scalePeaks,vote=voteSize,samples=detailSamples
  let pool
  scanPyramid=(...args)=>{
   const raw=scan(...args)
   pool.raw=raw.flat()
   return raw
  }
  scalePeaks=(...args)=>{
   const rows=peaks(...args)
   for(const p of rows)pool.peaks.push(p.b)
   return rows
  }
  voteSize=(...args)=>{
   const box=vote(...args)
   pool.base.push(box)
   return box
  }
  detailSamples=(ctx,scans,config,visit,empty)=>samples(ctx,scans,config,(box,x)=>{
   pool.detail.push(box)
   visit(box,x)
  },empty)
  return {TinyVision,run(model,p,w,h){
   pool={base:[],peaks:[],detail:[],raw:[]}
   pool.output=model.run(p,w,h)
   pool.raw=pool.raw.map(b=>clipPerson(b,w,h)).filter(b=>b.w>0&&b.h>0)
   return pool
  }}
 `)()
 const model=new api.TinyVision(bytes)
 return (p,w,h)=>api.run(model,p,w,h)
}

// A proposal with k possible targets can be used only once. More than k
// copies of that same neighbour list cannot change a maximum matching.
function compress(boxes,gt){
 const groups=new Map()
 for(const b of boxes){
  const edges=[]
  for(const [j,g] of gt.entries())if(iou(b,g)>=.50)edges.push(j)
  if(!edges.length)continue
  const key=edges.join(',')
  const row=groups.get(key)||[0,...edges]
  row[0]=Math.min(edges.length,row[0]+1)
  groups.set(key,row)
 }
 return Array.from(groups.values())
}

async function extract(folder,start,stride){
 const sharp=require('sharp')
 sharp.cache(false);sharp.concurrency(1)
 const run=trace(),rows=[]
 for(let i=start;i<truth.length;i+=stride){
  const {id,height,gt}=truth[i],stem=String(id).padStart(12,'0')
  assert.equal(+ledger[i][0],id)
  assert.equal(reference[i].key,'val8'+stem)
  const jpeg=fs.readFileSync(path.join(folder,stem+'.jpg'))
  assert.equal(createHash('sha256').update(jpeg).digest('hex'),ledger[i][1])
  const {data,info}=await sharp(jpeg).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  assert.equal(info.height,height)
  const pool=run(data,info.width,height)
  assert.deepEqual(pool.output.map(b=>[...xywh(b),b.score]),reference[i].boxes)
  const candidates=[...pool.base,...pool.peaks,...pool.detail]
  // Ensure that every reported box is in the collected pool, including
  // those recovered by the verifier and the overlapping-person classifier.
  const keys=new Set(candidates.map(b=>xywh(b).join(',')))
  for(const b of pool.output)assert(keys.has(xywh(b).join(',')),'untracked output for '+id)
  const people=gt.map(rect)
  rows.push({id,scored:compress(candidates,people),cells:compress(pool.raw,people)})
  if(i%40===start)console.error('worker',start,'photo',i)
 }
 return rows
}
async function generate(folder,workers){
 assert(Number.isInteger(workers)&&workers>=1&&workers<=8)
 const chunks=await Promise.all(Array.from({length:workers},(_,start)=>new Promise((resolve,reject)=>{
  const thread=new Worker(__filename,{workerData:[folder,start,workers]})
  thread.on('message',resolve).on('error',reject)
  thread.on('exit',code=>{if(code)reject(Error('worker exited '+code))})
 })))
 const rows=truth.map((r,i)=>chunks[i%workers][Math.floor(i/workers)])
 assert.deepEqual(rows.map(r=>r.id),truth.map(r=>r.id))
 process.stdout.write('[\n'+rows.map(r=>JSON.stringify(r)).join(',\n')+'\n]\n')
}
if(!isMainThread)extract(...workerData).then(rows=>parentPort.postMessage(rows))
else if(require.main===module&&process.argv[2]==='--extract'){
 generate(process.argv[3],Number(process.argv[4]||1)).catch(e=>{console.error(e);process.exitCode=1})
}

// Augment the matching instead of counting the same candidate twice.
// Subset bounds are optimized independently, so they need not add up.
function maximum(groups,targets){
 const owner=new Map(),edges=[]
 for(const [count,...ids] of groups)for(let k=0;k<count;k++)edges.push(ids)
 function augment(i,visited){
  for(const j of edges[i]){
   if(!targets.has(j)||visited.has(j))continue
   visited.add(j)
   if(!owner.has(j)||augment(owner.get(j),visited)){
    owner.set(j,i)
    return true
   }
  }
  return false
 }
 for(let i=0;i<edges.length;i++)augment(i,new Set())
 return owner.size
}

// Keep the release order, including the last-index tie break used by pose11.py.
function match(boxes,gt,ignore){
 const hits=new Set()
 let fp=0,prev=Infinity
 for(const row of boxes){
  assert(row[4]<=prev)
  prev=row[4]
  const b=rect(row)
  let index=-1,best=.5
  gt.forEach((g,i)=>{
   if(hits.has(i))return
   const v=iou(g,b)
   if(v>=best){best=v;index=i}
  })
  if(index>=0)hits.add(index)
  else if(!ignore.some(g=>iou(g,b)>=.5))fp++
 }
 return {hits,fp}
}

function report(rows){
 const yolo=read('yolo11-val8').rows,groups=read('groups11-labels').val8
 const keys=['all','small','near','seated','edge','occluded','overlap']
 const totals=keys.map(()=>Array(6).fill(0))
 let vfp=0,yfp=0
 assert.deepEqual(rows.map(r=>r.id),truth.map(r=>r.id))
 for(const [i,row]of rows.entries()){
  const r=truth[i],gt=r.gt.map(rect),ignore=r.ignore.map(rect)
  assert.equal(groups[i].id,r.id)
  assert.equal(yolo[i].key,'val8'+String(r.id).padStart(12,'0'))
  assert.equal(reference[i].key,yolo[i].key)
  const v=match(reference[i].boxes,gt,ignore),y=match(yolo[i].boxes,gt,ignore)
  vfp+=v.fp;yfp+=y.fp
  const output=compress(reference[i].boxes.map(rect),gt)
  const pool=row.scored.concat(row.cells)
  for(const [count,...ids] of pool){
   assert(Number.isInteger(count)&&count>0&&count<=ids.length)
   assert(ids.every((j,k)=>Number.isInteger(j)&&j>=0&&j<gt.length&&(!k||j>ids[k-1])))
  }
  const ids=keys.map((key,k)=>{
   if(!k)return gt.map((_,j)=>j)
   if(k<=3)return gt.flatMap((_,j)=>r.gt[j][4]&(1<<(k-1))?[j]:[])
   return groups[i][key]
  })
  for(const [k,list] of ids.entries()){
   const targets=new Set(list)
   const hits=pred=>list.filter(j=>pred.hits.has(j)).length
   const counts=[list.length,hits(v),hits(y),...([output,row.scored,pool].map(p=>maximum(p,targets)))]
   assert(counts[1]<=counts[3]&&counts[3]<=counts[4]&&counts[4]<=counts[5]&&counts[5]<=counts[0])
   counts.forEach((n,j)=>{totals[k][j]+=n})
  }
 }
 const [n,v,y]=totals[0]
 assert.deepEqual([n,v,vfp,y,yfp],[794,388,128,647,149])
 const f1=(tp,fp)=>200*tp/(n+tp+fp)
 // Invert 2*TP/(N+TP+FP) >= 2*y/(N+y+yfp) using integer counts.
 const required=fp=>Math.ceil(y*(n+fp)/(n+yfp))
 const budget=tp=>Math.floor((tp*(n+yfp)-n*y)/y)
 const summary=['group,people,v24,yolo11n_seg,output_max,scored_max,with_cells_max']
 keys.forEach((key,k)=>summary.push([key,...totals[k]].join(',')))
 const lines=['pool,max_tp,f1_if_zero_fp,f1_if_128_fp,fp_budget_at_target']
 for(const [k,t]of ['output','scored','with_cells'].entries()){
  const bound=totals[0][3+k]
  lines.push([t,bound,f1(bound,0).toFixed(4),f1(bound,vfp).toFixed(4),budget(bound)<0?'impossible':budget(bound)].join(','))
 }
 return [summary.join('\n'),lines.join('\n'),
  'TP needed for '+f1(y,yfp).toFixed(4)+'% at 0 FP / '+vfp+' FP: '+required(0)+' / '+required(vfp)].join('\n\n')
}

module.exports={compress,maximum,match,report}
if(isMainThread&&require.main===module&&process.argv[2]!=='--extract'){
 if(process.argv.length!==2)throw Error('Usage: node eval/proposals24.cjs [--extract JPEG_DIR [workers]]')
 console.log(report(read('proposals24')))
}
