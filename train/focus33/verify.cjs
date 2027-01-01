// Compare cached decisions, live inference and the independent release on dev only.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const {digest,original}=require('../wide26/trace.cjs')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {cached}=require('./features.cjs')
const {pack,unpack}=require('./codec.cjs')
const {createDetector,decide}=require('./detector.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
async function main(){
 const [manifest,root,file]=process.argv.slice(2)
 const bytes=fs.readFileSync(file),{body,rank,c,params}=unpack(bytes),hash=digest(body)
 assert.deepEqual(pack(body,rank,c),bytes)
 assert.deepEqual(body,fs.readFileSync(path.join(root,'stable/body.bin')))
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 const picked=new Map()
 const detector=createDetector(bytes),release=new Release(original)
 for(const row of rows){
  const {g,views}=cached(root,'dev',row,hash,!!c.view)
  const r=decide(g,row.width,row.height,views,params,c)
  const take=(key,condition)=>{if(condition&&!picked.has(key))picked.set(key,{row,r})}
  take('addition',r.boxes.some(b=>b.score< -1))
  take('empty',!r.base.length)
  take('regular',r.base.length>0&&sameBoxes(r.base,r.boxes))
  take('control',!sameBoxes(r.boxes,r.control))
  take('views',!sameBoxes(r.boxes,r.noViews))
  take('veto',r.boxes.filter(b=>b.score>=.7).length<r.base.length)
  if(picked.size===6)break
 }
 assert(picked.has('addition')&&picked.has('empty'))
 sharp.cache(false);sharp.concurrency(1)
 const photos=[]
 for(const {row,r} of new Map([...picked.values()].map(v=>[v.row.id,v])).values()){
  const {data:p,width:w,height:h}=await decode({...row,file:path.resolve(path.dirname(manifest),row.file)},sharp)
  const out=detector.compare(p,w,h)
  assert(sameBoxes(out.base,release.run(p,w,h)))
  assert(sameBoxes(out.boxes,detector.run(p,w,h)))
  for(const k of ['base','control','lite','boxes','noViews'])
   assert(sameBoxes(r[k],out[k]),'Cache mismatch on '+row.id+' '+k)
  photos.push({id:row.id,base:r.base.length,boxes:r.boxes.length,added:r.boxes.filter(b=>b.score< -1).length,
   cases:[...picked.entries()].filter(([,v])=>v.row.id===row.id).map(([key])=>key)})
 }
 console.log(JSON.stringify({parity:true,sha256:digest(bytes),photos},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
