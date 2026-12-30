'use strict'
// Reuse v13 boxes when available. Never train this classifier on evaluation
// images. The output feature matrix is in dev11 order, then in peak order.
const {api,net,scan,sharp,dir,read}=require('./io.cjs')
const {iou,scalePeaks,peakVector}=api
const fs=require('node:fs'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto')
function label(r,boxes){
 const seen=new Set()
 function best(b,skip){
  let j=-1,u=.5
  r.gt.forEach((g,i)=>{
   const v=iou(b,g)
   if(v>=u&&!skip.has(i)){j=i;u=v}
  })
  if(j>=0)return j
  return r.ignore.some(g=>iou(b,g)>=.5)?-2:-1
 }
 for(const b of boxes){
  const j=best(b,seen)
  if(j>=0)seen.add(j)
 }
 return b=>[best(b,new Set()),best(b,seen)]
}
async function main(){
 const rows=read(dir+'/pose11/dev11.json')
 const cache=process.argv[2]?read(process.argv[2]).rows:null
 assert.equal(createHash('sha256').update(rows.map(r=>r.id).join(',')).digest('hex'),
  '759804dab314459b43fd7019d47790f414599347477e3a241b9fda94ad3fc35b')
 const fd=fs.openSync('peaks.f','w')
 for(const [i,r]of rows.entries()){
  const {width:w,height:h}=r
  const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  if(cache)assert.equal(cache[i].key,'dev11'+String(r.id).padStart(12,'0'))
  const base=cache?cache[i].boxes.map(([x,y,w,h,score])=>({x,y,w,h,score})):net.run(p,w,h)
  const peaks=scalePeaks(net.person,p,w,h,scan(r,'atss6'))
  const match=label(r,base)
  for(const e of peaks){
   // Covering an existing box is a training-only indicator. For these
   // samples exclude that box from the context and allow any person.
   const other=base.filter(b=>iou(e.b,b)<.36)
   const overlap=other.length!==base.length
   const x=peakVector(p,w,h,e.b,e,peaks,other)
   const [any,extra]=match(e.b)
   assert(x.length===713&&x.every(Number.isFinite))
   fs.writeSync(fd,Buffer.from(Float32Array.of(i,+overlap,overlap?any:extra,...x).buffer))
  }
  if(i%100===0)console.log('photo',i)
 }
 fs.closeSync(fd)
}
main().catch(e=>{console.error(e);process.exitCode=1})
