'use strict'
// Run from the v20 replay directory. Only the development split is scanned.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=process.env.TV_ROOT||path.resolve(__dirname,'../..')
const {read,dir,sharp}=require(root+'/train/scale14/io.cjs')
const src=fs.readFileSync(root+'/release/tiny-vision-5k-v21.js','utf8')
const needle='const z=detailScore(X,weights)+config[23]/100'
assert(src.includes(needle))
const code=fs.readFileSync(process.env.TV_PEERS||root+'/person/peers22.js','utf8')
const api=Function('module',src.replace(needle,needle+';detail.push({...b,score:z})')+'\n'+code+
 ';let detail;return {TinyVision,peerVector22,iou,clipPerson,trace(m,p,w,h){detail=[];m.person.detect(p,w,h,-Infinity,64,false,m.coverage);return detail}}')()
const model=new api.TinyVision(fs.readFileSync(root+'/release/vision-5k-v21.bin'))
const rows=read(path.join(dir,'pose11/dev11.json'))
const tags=['d15atss6','d15focus2e10','wide19','max19','fine17']
const peaks=tags.map(t=>read(t+'.json'))
const settings=Uint8Array.from([75,40,3,30,35,50,90,50,6,4])
const bytes=new Uint8Array(102)
bytes.set(settings,92)
const asPeak=([x,y,w,h,score])=>({b:{x,y,w,h,score},x:[]})
async function run(){
 const out=[]
 for(const [i,r] of rows.entries()){
  const [a,b,wide,local,fine]=peaks.map(v=>v[i])
  for(const q of [a,b,wide,local,fine])assert.equal(q.id,r.id)
  const base=a.boxes,c=model.config
  if(!base.length)continue
  const {width:w,height:h}=r,p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  const evidence=[a,base.length>=model.peaks[0]?wide:b,local,base.length>=c[26]?fine:{peaks:[]}]
   .map(row=>row.peaks.map(asPeak))
  const raw=api.trace(model,p,w,h)
  for(const box of raw){
   const q=api.clipPerson(box,w,h)
   if(q.w<c[12]||q.h<c[13]||base.some(g=>api.iou(g,q)>=c[2]/100))continue
   const x=api.peerVector22(model,p,w,h,q,base,evidence,raw,bytes)
   assert(x.length===84&&x.every(Number.isFinite))
   out.push(i,q.x,q.y,q.w,q.h,q.score,...x)
  }
 }
 fs.writeFileSync('peers22.f64',Buffer.from(Float64Array.from(out).buffer))
 fs.writeFileSync('peers22.cfg',settings)
}
run().catch(e=>{console.error(e);process.exitCode=1})
