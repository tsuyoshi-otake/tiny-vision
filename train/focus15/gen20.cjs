'use strict'
const fs=require('fs'),path=require('path'),assert=require('node:assert/strict')
const root=process.env.TV_ROOT||path.resolve(__dirname,'../..')
const {read,dir,sharp}=require(root+'/train/scale14/io.cjs')
const src=fs.readFileSync(root+'/release/tiny-vision-5k-v19.js','utf8')
const code=fs.readFileSync(process.env.TV_FILTER||root+'/person/filter20.js','utf8')
const {TinyVision,baseEvidence}=Function('module',src+'\n'+code+';return {TinyVision,baseEvidence}')()
const model=new TinyVision(fs.readFileSync(root+'/release/vision-5k-v19.bin'))
const rows=read(path.join(dir,'pose11/dev11.json'))
function cache(name){
 const data=read(name+'.json'),file=fs.readFileSync(name+'.f')
 const x=new Float32Array(file.buffer,file.byteOffset,file.length/4)
 let pos=0
 for(const [i,r]of data.entries()){
  assert.equal(rows[i].id,r.id)
  r.aux=r.peaks.map(([x0,y,w,h,score])=>{
   const q={b:{x:x0,y,w,h,score},x:Array.from(x.subarray(pos+45,pos+153))}
   pos+=153
   return q
  })
 }
 assert.equal(pos,x.length)
 return data
}
const [a,b,wide,local]=['d15atss6','d15focus2e10','wide19','max19'].map(cache)
const fine=read('fine17.json')
async function main(){
 const out=[]
 for(const [i,r]of rows.entries()){
  const base=a[i].boxes
  if(!base.length)continue
  const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  const right=base.length>=model.peaks[0]?wide:b
  const more=base.length>=model.config[26]?fine[i].peaks.map(([x,y,w,h,score])=>({b:{x,y,w,h,score}})):[]
  const peaks=[a[i].aux,right[i].aux,local[i].aux,more]
  for(const q of base){
   const x=baseEvidence(model,p,r.width,r.height,q,base,peaks)
   assert(x.length===135&&x.every(Number.isFinite))
   out.push(...x)
  }
 }
 fs.writeFileSync('filter20.f64',Buffer.from(Float64Array.from(out).buffer))
}
main().catch(e=>{console.error(e);process.exitCode=1})
