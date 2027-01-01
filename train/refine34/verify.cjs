// Check real pixels against shared execution, cached development decisions,
// single-model inference and the original release. No evaluation set inputs.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const sharp=require('sharp'),Release=require('../../release/tiny-vision-5k-v25.3.js')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {original,digest}=require('../wide26/trace.cjs')
const {read}=require('./cache.cjs')
const {unpack,pack}=require('./codec.cjs')
const {createDetector,decide}=require('./detector.cjs')
const {both}=require('./paired.cjs')

async function main(){
 const [manifest,root,t]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 const names=['single','refine']
 const models=names.map(k=>{
  const bytes=fs.readFileSync(path.join(__dirname,'vision-'+k+'.bin'))
  const {body,rank,c,params}=unpack(bytes)
  assert.deepEqual(pack(body,rank,c),bytes)
  assert.deepEqual(body,fs.readFileSync(path.join(t,'stable/body.bin')))
  return {c,params,sha256:digest(bytes),detector:createDetector(bytes)}
 })
 const chosen=new Map()
 for(const row of rows){
  const {g,views,probe}=read(row,root,t,'dev')
  const pair=models.map(({c,params})=>decide(g,views,row.width,row.height,probe,params,c))
  function take(k,ok){if(ok&&!chosen.has(k))chosen.set(k,{row,pair})}
  take('empty',!pair[0].base.length)
  take('unchanged',pair[0].base.length&&pair.every(r=>sameBoxes(r.base,r.boxes)))
  take('veto',pair.some(r=>r.base.length!==r.prior.length))
  take('trusted',pair.some(r=>r.prior.length!==r.beforeLearned.length))
  take('learned',pair[1].boxes.length!==pair[1].beforeLearned.length)
  take('difference',!sameBoxes(pair[0].boxes,pair[1].boxes))
  if(chosen.size===6)break
 }
 assert.equal(chosen.size,6)
 const model=new Release(original),run=both(),photos=[]
 sharp.concurrency(1);sharp.cache(false)
 for(const {row,pair} of new Map([...chosen.values()].map(v=>[v.row.id,v])).values()){
  const {width:w,height:h,data:p}=await decode(row,sharp)
  const results=run(p,w,h),base=model.run(p,w,h)
  for(const [i,{detector}] of models.entries()){
   const out=detector.compare(p,w,h)
   assert(sameBoxes(out.base,base))
   assert(sameBoxes(out.boxes,detector.run(p,w,h)))
   for(const k of ['boxes','base','control','noProbe','prior','beforeLearned','side','legacy']){
    assert(sameBoxes(out[k],results[i][k]),'Paired mismatch '+row.id+' '+k)
    assert(sameBoxes(out[k],pair[i][k]),'Cache mismatch '+row.id+' '+k)
   }
  }
  photos.push({id:row.id,base:base.length,counts:results.map(r=>r.boxes.length),
   checks:[...chosen.entries()].filter(([,e])=>e.row.id===row.id).map(([k])=>k)})
 }
 console.log(JSON.stringify({sha256:models.map(m=>m.sha256),parity:true,photos},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
