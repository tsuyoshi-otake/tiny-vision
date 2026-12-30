'use strict'
// From an empty working directory, run prepare24.py, then gen24.cjs train.
// The optional dev replay runs in a separate v23 work directory.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {read,sharp,dir,scan}=require('../scale14/io.cjs')
const extract=require('../scale14/grids.cjs')
const {label}=require('../focus15/gen15.cjs')
const root=path.resolve(__dirname,'../..')
const source=file=>fs.readFileSync(path.join(root,file),'utf8')
let src=source('release/tiny-vision-5k-v23.js')
function tap(needle,statement){
 assert.equal(src.split(needle).length,2)
 src=src.replace(needle,needle+';'+statement)
}
tap('const z=detailScore(X,weights)+config[23]/100','detail.push({...b,score:z})')
tap('const b=grid(deltas.subarray(312),837,1909,a)','stages=[a,b]')
const api=Function('module',src+'\n'+source('person/overlap24.js')+`
 let stages,detail
 return {TinyVision,iou,scalePeaks,scanPyramid,features24,overlap24,
  stages:()=>stages,
  trace(m,p,w,h){
   detail=[]
   const all=m.person.detect(p,w,h,-Infinity,64,false,m.coverage)
   return {all,detail}
  }}
`)()
const model=new api.TinyVision(fs.readFileSync(path.join(root,'release/vision-5k-v23.bin')))
const tags=['atss6','focus2e10']
const c=model.config,[group,cap,nms]=model.peaks,minimum=c[2]/100

async function grids(){
 for(const [i,stage] of api.stages().entries())fs.writeFileSync(tags[i]+'.raw',stage)
 fs.mkdirSync('grids',{recursive:true})
 for(const [i,r] of read('images24.json').train.entries()){
  if(i%100===0)console.log('grids',i)
  const {metadata,pixels}=await extract(r)
  fs.writeFileSync('grids/'+r.id+'.json',metadata)
  fs.writeFileSync('grids/'+r.id+'.bin',pixels)
 }
}

async function photo(r){
 const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
 assert.equal(p.length,4*r.width*r.height)
 return p
}

function streams(r,p,base,negative){
 const {width:w,height:h}=r
 const [a,b]=negative?api.scanPyramid(model.grids,p,w,h,c,null):tags.map((tag,k)=>{
  const counts=new Map()
  return scan(r,tag,c[k?15:17]/100).filter(q=>{
   const n=counts.get(q.s)||0
   counts.set(q.s,n+1)
   return n<60
  })
 })
 const peaks=(raw,k=c[14],local=0)=>api.scalePeaks(model.person,p,w,h,raw,c[12],c[13],k,local)
 return [peaks(a),peaks(b,base.length>=group?cap:c[14]),peaks(a,c[14],nms/100)]
}

function pairs(r,trace,evidence,base){
 const seen=label(r,[...base].sort((a,b)=>b.score-a.score)).seen
 const rows=[]
 // The original training cache stored coordinates, scores and max IoU in float32.
 // Keep the same object in its own stream so features24 can skip that peak.
 const rounded=evidence.map(peaks=>peaks.map(({b})=>{
  const [x,y,w,h,score]=[b.x,b.y,b.w,b.h,b.score].map(Math.fround)
  const u=Math.fround(Math.max(...base.map(q=>api.iou(q,b))))
  return {x,y,w,h,score,u}
 }))
 const support=[...rounded,trace.all.filter(q=>q.score<.7),trace.detail]
 for(const [tag,index] of [0,2,1].entries())for(const p of rounded[index]){
  if(p.u<minimum||p.u>=.70)continue
  let u=0,b
  for(const q of base){
   const v=api.iou(q,p)
   if(v>u){u=v;b=q}
  }
  const novel=r.gt.some((g,j)=>!seen.has(j)&&api.iou(p,g)>=.5)
  if(!novel&&r.ignore.some(g=>api.iou(p,g)>=.5))continue
  const distinct=r.gt.some((g,j)=>seen.has(j)&&api.iou(b,g)>=.5)
  const x=api.features24(p,b,u,base.length,r.width,r.height,tag,support)
  assert(x.length===74&&x.every(Number.isFinite))
  rows.push([+(novel&&distinct),...x])
 }
 return rows
}

async function train(){
 const {train,neg}=read('images24.json'),rows=[]
 assert.equal(train.length,1353)
 assert.equal(neg.length,250)
 for(const [negative,photos] of [[false,train.slice(0,1350)],[true,neg]]){
  for(const [i,r] of photos.entries()){
   if(i%100===0)console.log(negative?'neg':'train',i,'of',photos.length)
   const p=await photo(r),trace=api.trace(model,p,r.width,r.height)
   const base=trace.all.filter(q=>q.score>=.7)
   if(base.length)rows.push(...pairs(r,trace,streams(r,p,base,negative),base))
  }
 }
 console.log(rows.length,'pairs',rows.reduce((n,r)=>n+r[0],0),'positives')
 fs.writeFileSync('pairs24.f64',Buffer.from(Float64Array.from(rows.flat()).buffer))
}

async function dev(){
 const refs=read(path.join(dir,'pose11/dev11.json'))
 const data=['d15atss6','d15focus2e10','max19','wide19'].map(name=>read(name+'.json'))
 const bytes=fs.readFileSync(path.join(root,'person/overlap24.bin'))
 const runs=read('kept24.json')
 const add=runs.map(()=>refs.map(()=>[]))
 const box=([x,y,w,h,score])=>({x,y,w,h,score})
 for(const [i,r] of refs.entries()){
  const [a,b,local,wide]=data.map(rows=>rows[i])
  for(const row of [a,b,local,wide])assert.equal(row.id,r.id)
  if(!a.boxes.length)continue
  const {width:w,height:h}=r
  const {all,detail}=api.trace(model,await photo(r),w,h)
  const base=all.filter(q=>q.score>=.7)
  assert.equal(base.length,a.boxes.length)
  assert(base.every((q,j)=>api.iou(q,a.boxes[j])>.9999))
  const evidence=[a,base.length>=group?wide:b,local].map(row=>row.peaks.map(t=>({b:box(t)})))
  for(const [rep,pred] of runs.entries()){
   const out=api.overlap24(w,h,all,evidence,detail,pred[i].map(box),minimum,bytes)
   add[rep][i]=out.map(q=>[q.x,q.y,q.w,q.h,q.score])
  }
 }
 fs.writeFileSync('added24.json',JSON.stringify(add))
}

async function main(command){
 if(command==='grids')return grids()
 if(command==='train')return train()
 if(command==='dev')return dev()
 throw Error('Expected grids, train or dev')
}
main(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1})
