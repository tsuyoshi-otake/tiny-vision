// Check the selected D32A model on dev pixels. Choose photographs by the
// behavior of the detector, without using any annotation to choose them.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const sharp=require('sharp')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {digest,original}=require('../wide26/trace.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const {pack,unpack}=require('./codec.cjs')
const {keys}=require('./features.cjs')
const {createGrid}=require('./grid.cjs')
const {createDetector,decide}=require('./detector.cjs')

function cached(root,row,hashes,index){
 const g=JSON.parse(fs.readFileSync(path.join(root,'dev',row.id+'.bin')))
 assert.equal(g.id,row.id)
 assert.deepEqual(g.hashes,hashes,'Wrong CNN checkpoints for photo '+row.id)
 assert.equal(g.side.length,hashes.length)
 return {original:g.original,a:g.a,legacy:g.legacy,side:[g.side[index]]}
}
function additions(out,base){
 // Recovered and ranked proposals have negative scores. A shifted primary
 // rectangle keeps its release score and is not an additional detection.
 return out.filter(b=>b.score<0&&!base.some(a=>sameBoxes([b],[a]))).length
}
function pick(rows,read,rank,settings){
 const selected=new Map()
 for(const row of rows){
  const g=read(row)
  const {base,control,boxes,lite}=decide(g,row.width,row.height,rank,settings)
  const added=additions(boxes,base)
  const changedControl=!sameBoxes(boxes,control),changedLite=!sameBoxes(boxes,lite)
  const sample=(name,take)=>{if(take&&!selected.has(name))selected.set(name,row)}
  sample('both',changedControl&&changedLite)
  sample('addition',added>0&&boxes.length>base.length)
  sample('control',changedControl)
  sample('lite',changedLite)
  sample('extra',additions(boxes,lite)>0)
  sample('empty',base.length===0)
  sample('regular',base.length>0&&!changedControl&&!changedLite)
  if(selected.size===7)break
 }
 for(const name of ['addition','both'])assert(selected.has(name),'No dev case for '+name)
 return [...new Set(selected.values())]
}

async function main(){
 const [manifest,root,file]=process.argv.slice(2)
 assert(manifest&&root&&file,'Expected DEV_MANIFEST CACHE_ROOT MODEL')
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 const data=fs.readFileSync(file),{body,rank,settings}=unpack(data)
 const bytes=pack(body,rank,settings)
 assert.deepEqual(bytes,data,'Model did not round-trip')
 const trained=keys.map(key=>fs.readFileSync(path.join(root,key,'body.bin')))
 const hashes=trained.map(digest),index=hashes.indexOf(digest(body))
 assert(index>=0,'Selected body missing from training cache')
 assert.deepEqual(trained[index],body)
 const read=row=>cached(root,row,hashes,index)
 const subset=pick(rows,read,rank,settings)
 const grid=createGrid([body]),release=new Release(original),net=createDetector(bytes)
 const photos=[]
 sharp.concurrency(1);sharp.cache(false)
 for(const row of subset){
  const {data:p,width:w,height:h}=await decode({...row,file:path.resolve(path.dirname(manifest),row.file)},sharp)
  const saved=read(row),live=grid.run(p,w,h)
  // Cache files are JSON. Normalize live -0 values the same way.
  assert.deepEqual(JSON.parse(JSON.stringify(live)),saved,'Single vs batch grid at '+row.id)
  const expected=decide(saved,w,h,rank,settings)
  const actual=net.compare(p,w,h)
  for(const k of ['base','control','lite','boxes']){
   assert(sameBoxes(actual[k],expected[k]),'Cached vs live '+k+' at '+row.id)
  }
  const {base,control,lite,boxes}=actual
  assert(sameBoxes(base,release.run(p,w,h)),'v25.3 mismatch at '+row.id)
  assert(sameBoxes(boxes,net.run(p,w,h)),'run/compare mismatch at '+row.id)
  photos.push({id:row.id,base:base.length,control:control.length,lite:lite.length,
   boxes:boxes.length,added:additions(boxes,base),
   addedVsLite:additions(boxes,lite),changedVsControl:!sameBoxes(boxes,control),
   changedVsLite:!sameBoxes(boxes,lite)})
 }
 assert(photos.some(p=>p.added&&p.boxes>p.base)&&photos.some(p=>p.changedVsControl&&p.changedVsLite))
 console.log(JSON.stringify({sha256:digest(bytes),packedBytes:bytes.length,checkpoint:keys[index],
  parity:true,photos},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
