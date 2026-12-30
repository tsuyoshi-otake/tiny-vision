// Generate two alternative proposal sets on dev11 using the v15 scan caches.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=path.resolve(process.env.TV_ROOT||path.join(__dirname,'../..'))
const {scan,sharp,read,dir}=require(path.join(root,'train/scale14/io.cjs'))
const source=fs.readFileSync(path.join(root,'release/tiny-vision-5k-v19.js'),'utf8')
const {TinyVision,scalePeaks,peakVector,headLikelihood,iou}=Function('module',source+
 ';return {TinyVision,scalePeaks,peakVector,headLikelihood,iou}')()
const model=new TinyVision(fs.readFileSync(path.join(root,'release/vision-5k-v19.bin')))

const [group,cap,nms]=model.peaks
const c=model.config

function proposals(row,p,base,isB,fd){
 const {width:w,height:h}=row,counts=new Map()
 const raw=scan(row,isB?'focus2e10':'atss6',c[isB?15:17]/100).filter(b=>{
  const n=counts.get(b.s)||0
  counts.set(b.s,n+1)
  return n<60
 })
 const peaks=scalePeaks(model.person,p,w,h,raw,c[12],c[13],isB?cap:c[14],isB?0:nms/100)
 return peaks.map(e=>{
  const b=e.b,overlap=Math.max(0,...base.map(a=>iou(a,b)))
  const x=peakVector(p,w,h,b,e,peaks,base.filter(a=>iou(a,b)<c[2]/100),true)
  assert.ok(x.length===153&&x.every(Number.isFinite))
  fs.writeSync(fd,Buffer.from(Float32Array.from(x).buffer))
  // Preserve the d15 field order. The two training labels are unused.
  return [b.x,b.y,b.w,b.h,b.score,null,null,overlap,headLikelihood(p,w,h,b,model.headWeights)]
 })
}

async function main(){
 const rows=read(path.join(dir,'pose11/dev11.json')),cache=read('d15atss6.json')
 assert.equal(rows.length,617)
 assert.deepEqual(rows.map(r=>r.id),cache.map(r=>r.id))
 const files=['max19','wide19'].map(name=>({name,fd:fs.openSync(name+'.f','w'),data:[]}))
 try{
  for(const [i,row] of rows.entries()){
   const {boxes}=cache[i],p=await sharp(row.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   for(const [k,f] of files.entries()){
    const peaks=k&&boxes.length<group?[]:proposals(row,p,boxes,!!k,f.fd)
    f.data.push({id:row.id,peaks})
   }
  }
 }finally{
  for(const f of files)fs.closeSync(f.fd)
 }
 for(const f of files)fs.writeFileSync(f.name+'.json',JSON.stringify(f.data))
}
main().catch(e=>{console.error(e);process.exitCode=1})
