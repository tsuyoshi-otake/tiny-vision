// Generate both training matrices from the frozen v13 detector and dev11 photos.
// Optional argument: a v13 dev11 box file saved at the default 0.70 threshold.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto')
const root=path.resolve(process.env.TV_ROOT||path.join(__dirname,'../..'))
const {api,net,scan,sharp,read,dir}=require(path.join(root,'train/scale14/io.cjs'))
const {iou,scalePeaks,peakVector,headLikelihood}=api
const head=fs.readFileSync(path.join(root,'person/head.bin'))
const branches=[['atss6',1.35],['focus2e10',2.50]]

function label(r,boxes){
 const seen=new Set(),labels=[]
 function best(b,skip){
  let j=-1,u=.5
  r.gt.forEach((g,i)=>{
   const z=iou(g,b)
   if(z>=u&&!skip.has(i)){j=i;u=z}
  })
  if(j>=0)return j
  return r.ignore.some(g=>iou(b,g)>=.5)?-2:-1
 }
 for(const b of boxes){
  const j=best(b,seen)
  labels.push(j)
  if(j>=0)seen.add(j)
 }
 return {labels,seen,best}
}

function candidates(file,r,p,boxes,{labels,seen,best}){
 const {width:w,height:h}=r,counts=new Map()
 // The training cache has up to 80 per level. Match the browser's top 60.
 const raw=scan(r,file.tag,file.maxAspect).filter(b=>{
  if(file.maxCell!=null&&b.s>file.maxCell)return false
  const n=counts.get(b.s)||0
  counts.set(b.s,n+1)
  return n<60
 })
 const all=scalePeaks(net.person,p,w,h,raw)
 const peaks=[]
 for(const e of all){
  const b=e.b,overlap=Math.max(0,...boxes.map(a=>iou(b,a)))
  const context=boxes.filter(a=>iou(b,a)<.36)
  const x=peakVector(p,w,h,b,e,all,context,true)
  assert(x.length===153&&x.every(Number.isFinite))
  fs.writeSync(file.fd,Buffer.from((file.precision||Float32Array).from(x).buffer))
  const score=headLikelihood(p,w,h,b,head)
  peaks.push([b.x,b.y,b.w,b.h,b.score,best(b,new Set()),best(b,seen),overlap,score])
 }
 const gt=r.gt.map(g=>[g.x,g.y,g.w,g.h,+g.small,+g.near,+g.seated])
 file.data.push({id:r.id,n:gt.length,gt,labels,boxes,peaks})
}

async function generate(cacheFile){
 const rows=read(path.join(dir,'pose11/dev11.json'))
 const ids=rows.map(r=>r.id).join(',')
 assert.equal(createHash('sha256').update(ids).digest('hex'),
  '759804dab314459b43fd7019d47790f414599347477e3a241b9fda94ad3fc35b')
 const cache=cacheFile?read(cacheFile):null
 if(cache){
  assert.equal(cache.metrics.tag,'v13')
  assert.equal(cache.metrics.set,'dev11')
  assert.equal(cache.rows.length,rows.length)
 }
 const files=branches.map(([tag,maxAspect])=>({
  tag,maxAspect,fd:fs.openSync('d15'+tag+'.f','w'),data:[]
 }))
 try{
  for(const [i,r] of rows.entries()){
   const {width:w,height:h}=r
   const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   assert.equal(p.length,4*w*h)
   if(cache)assert.equal(cache.rows[i].key,'dev11'+String(r.id).padStart(12,'0'))
   const output=cache?cache.rows[i].boxes:net.run(p,w,h).map(b=>[b.x,b.y,b.w,b.h,b.score])
   const boxes=output.map(([x,y,w,h,score])=>({x,y,w,h,score}))
   const targets=label(r,boxes)
   for(const f of files)candidates(f,r,p,boxes,targets)
   if(i%100===0)console.log('dev11',i+1,'of',rows.length)
  }
 }finally{
  for(const f of files)fs.closeSync(f.fd)
 }
 for(const f of files)fs.writeFileSync('d15'+f.tag+'.json',JSON.stringify(f.data))
}

if(require.main===module)generate(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1})

module.exports={label,candidates}
