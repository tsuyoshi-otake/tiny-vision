// node hl/compare.cjs <executable|-> <jpeg-dir> <baseline-dir> <out-dir> [labels.json]
// baseline-dir holds the per-image results from baseline.cjs. Use "-" for a
// baseline-only audit. Default splits are val8 + check8. An explicit labels
// array is scored as "fresh" (also checks fresh.csv next to it if present).
//
// Use a new output directory per run. For 4 concurrent processes set N=4
// and PART=0,1,2,3 respectively. Then use N=4 SUM=1 with the same arguments.
// RUN_ID can be set to a common unique token for all processes and the merge.
// Each lane has one untimed warmup. The pipe is little endian in both
// directions: uint32 width, height, then w*h*4 RGBA bytes; int32 count,
// then count int32 tuples (x, y, w, h, score) in descending score order.
// Timing starts before writing the request and ends on receipt of all bytes.
// JPEG decode, hashing, scoring, JSON and process creation are excluded.
// totals.json reports micro metrics and speedup = sum(v262 ns) / sum(hl ns).
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {detector}=require('./pipe.cjs'),{createHash}=require('node:crypto'),sharp=require('sharp')
const read=fs.readFileSync,hash=data=>createHash('sha256').update(data).digest('hex')
const root=(...args)=>path.join(__dirname,'..',...args)
const [exe,dir,base,out,fresh]=process.argv.slice(2)
assert(exe&&dir&&base&&out,'Pass executable or -, JPEG dir, baseline dir and new output dir')
const merge=process.env.SUM==='1',n=Number(process.env.N??1),part=Number(process.env.PART??0)
const splits=fresh?['fresh']:['val8','check8']
const labelBytes=read(fresh||root('results/pose11-boxes.json'))
const labels=JSON.parse(labelBytes),ref=JSON.parse(read(root('results/coco26.2.json')))
const csvHashes={}
const items=splits.flatMap(split=>{
 const annotations=fresh?labels:labels[split]
 const manifest=fresh?path.join(path.dirname(fresh),'fresh.csv'):root('corpus',split+'.csv')
 let lines
 if(!fresh||fs.existsSync(manifest)){
  const raw=read(manifest)
  csvHashes[split]=hash(raw)
  lines=raw.toString().trim().split(/\r?\n/).slice(1)
  assert.equal(lines.length,annotations.length)
 }
 return annotations.map((label,i)=>{
  const key=String(label.id).padStart(12,'0')
  assert(Number.isSafeInteger(label.id)&&/^\d{12}$/.test(key))
  const [id,digest]=lines?lines[i].split(','):[]
  if(lines){assert.equal(+id,label.id);assert(/^[a-f0-9]{64}$/.test(digest))}
  return {label,split,digest,key,jpg:path.join(dir,key+'.jpg'),baseline:path.join(base,key+'.json'),file:path.join(out,key+'.json')}
 })
})
assert.equal(new Set(items.map(x=>x.key)).size,items.length)
assert(Number.isInteger(n)&&n>=1&&n<=items.length)
assert(Number.isInteger(part)&&part>=0&&part<n)
assert(merge||n===1||process.env.PART!==undefined,'Set PART for each lane')
const binary=exe==='-'?null:read(exe)
const settings={lanes:n,run:process.env.RUN_ID||null,node:process.version,sharp:sharp.versions.sharp,
 iou:.5,labels:hash(labelBytes),csv:csvHashes,script:hash(read(__filename)),pipe:hash(read(require.resolve('./pipe.cjs'))),
 executable:binary&&hash(binary),bytes:binary&&binary.length,js:ref.settings.js[1],weights:ref.settings.weights}
const signature=hash(JSON.stringify(settings))
const partFile=i=>path.join(out,'part-'+i+'.json')
const totals=path.join(out,'totals.json')
function save(file,data){
 const bytes=JSON.stringify(data)
 fs.writeFileSync(file,bytes,{flag:'wx'})
 return hash(bytes)
}

function iou({x,y,w,h},[u,v,a,b]){
 const z=Math.max(0,Math.min(x+w,u+a)-Math.max(x,u))*Math.max(0,Math.min(y+h,v+b)-Math.max(y,v))
 return z/(w*h+a*b-z||1)
}

// Same priority, one-to-one assignment, tie handling and ignored regions as
// eval/pose11.py. Do not discard the recovered detections with negative scores.
function match(boxes,{gt,ignore}){
 const seen=new Set()
 let ignored=0
 for(const box of boxes){
  let high=.5,best=-1
  gt.forEach((g,i)=>{
   const score=iou(box,g)
   if(!seen.has(i)&&score>=high){best=i;high=score}
  })
  if(best>=0)seen.add(best)
  else if(ignore.some(g=>iou(box,g)>=.5))ignored++
 }
 return {people:gt.length,tp:seen.size,fp:boxes.length-seen.size-ignored,ignored}
}

function summary(rows,key){
 const samples=rows.map(row=>row[key])
 const sum=k=>samples.reduce((s,r)=>s+r[k],0)
 const images=rows.length,people=sum('people'),tp=sum('tp'),fp=sum('fp'),ignored=sum('ignored')
 const wall=samples.map(r=>r.ns).sort((a,b)=>a-b)
 const totalMs=sum('ns')/1e6
 const medianMs=(wall[(images-1)>>1]+wall[images>>1])/2e6
 return {images,people,tp,fp,fn:people-tp,ignored,precision:tp/(tp+fp||1),recall:tp/(people||1),
  f1:2*tp/(people+tp+fp||1),totalMs,meanMs:totalMs/images,medianMs,p95Ms:wall[Math.ceil(.95*images)-1]/1e6}
}

async function processLane(){
 fs.mkdirSync(out,{recursive:true})
 assert(!fs.existsSync(totals)&&!fs.existsSync(partFile(part)),'Use a new output directory')
 sharp.cache(false);sharp.concurrency(1)
 const engine=binary&&detector(exe),rows=[]
 const timer=engine&&setTimeout(()=>engine.kill(),60000)
 try{
  for(let i=part;i<items.length;i+=n){
   const {label,split,digest,key,jpg,baseline,file}=items[i]
   const source=read(baseline),v262=JSON.parse(source)
   const bytes=read(jpg),jpeg=hash(bytes)
   if(digest)assert.equal(jpeg,digest,key)
   assert.equal(jpeg,v262.jpeg,key)
   assert.equal(label.id,v262.id,key)
   assert(Number.isSafeInteger(v262.ns)&&v262.ns>0,key)
   const {data,info:{width:w,height:h}}=await sharp(bytes).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   assert.equal(w,v262.w,key);assert.equal(h,v262.h,key)
   assert.equal(h,label.height,key)
   if(label.width!==undefined)assert.equal(w,label.width,key)
   const rgba=hash(data)
   assert.equal(rgba,v262.rgba,key);assert.equal(data.length,w*h*4,key)
   const row={i,split,id:label.id,w,h,jpeg,rgba,source:hash(source),
    v262:{...match(v262.boxes,label),boxes:v262.boxes,ns:v262.ns,cpuUs:v262.cpuUs}}
   if(engine){
    timer.refresh()
    const warmup=i===part?await engine.run(data,w,h):null
    const trial=await engine.run(data,w,h)
    if(warmup)assert.deepEqual(warmup.boxes,trial.boxes,'Warmup and measured boxes differ')
    row.hl={...match(trial.boxes,label),...trial}
   }
   rows.push({i,sha:save(file,row)})
  }
  if(engine)await engine.finish()
  save(partFile(part),{signature,part,rows})
 }finally{
  if(engine){clearTimeout(timer);engine.kill()}
 }
}

function summarize(){
 const rows=[]
 for(let p=0;p<n;p++){
  const lane=JSON.parse(read(partFile(p)))
  assert.equal(lane.signature,signature,'Stale inputs, executable or settings in lane '+p)
  assert.equal(lane.part,p)
  assert.equal(lane.rows.length,Math.ceil((items.length-p)/n))
  lane.rows.forEach(({i,sha},j)=>{
   assert.equal(i,p+j*n)
   const {label,split,jpg,baseline,file}=items[i]
   const bytes=read(file),row=JSON.parse(bytes)
   assert.equal(sha,hash(bytes),file)
   assert.equal(row.id,label.id);assert.equal(row.i,i);assert.equal(row.split,split)
   assert.equal(row.source,hash(read(baseline)),baseline)
   assert.equal(row.jpeg,hash(read(jpg)),jpg)
   rows[i]=row
  })
 }
 const results={}
 for(const split of [...splits,'combined']){
  const batch=split==='combined'?rows:rows.filter(r=>r.split===split)
  const v262=summary(batch,'v262')
  if(!fresh)for(const [k,v] of Object.entries(ref.results[split]))assert.equal(v262[k],v,split+' '+k)
  const hl=binary&&summary(batch,'hl')
  results[split]=hl?{v262,hl,speedup:v262.totalMs/hl.totalMs}:{v262}
 }
 const output={settings,results}
 save(totals,output)
 console.log(JSON.stringify(output,null,2))
}

async function main(){
 if(!merge)await processLane()
 if(merge||n===1)summarize()
}
main().catch(e=>{console.error(e);process.exitCode=1})
