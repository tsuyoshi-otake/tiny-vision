// Regression checks for the v12 photo path. No photos or network needed.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const js=fs.readFileSync('release/tiny-vision-5k-v12.js','utf8')
const {TinyVision,detailFeatures,detailScore,rankContext,recoverPeople,replaceView}=Function('module',js+`
return {TinyVision,detailFeatures,detailScore,rankContext,recoverPeople,
 replaceView:fn=>{detailView=fn}}
`)()
const model=fs.readFileSync('release/vision-5k-v12.bin')
const previous=fs.readFileSync('release/vision-3k-v11.bin')
const net=new TinyVision(model),old=require('./model.cjs')('v11plus')
const learned=net.coverage.subarray(65),score=learned.subarray(0,68)
const weights=learned.subarray(68,695),cfg=learned.subarray(695)
assert.equal(cfg.length,25)
assert.deepEqual(score,fs.readFileSync('person/score.bin'))
assert.deepEqual(weights,fs.readFileSync('person/detail.bin'))
assert.deepEqual(Buffer.concat([model.subarray(0,2325),model.subarray(-500)]),previous)
for(const i of [48,679,683,687,691]){
 const bad=Buffer.from(model)
 bad.writeFloatLE(NaN,2325+i)
 assert.throws(()=>new TinyVision(bad),/classifier scale/)
}
for(const [i,v] of [[0,0],[1,0],[3,125],[4,0],[24,121]]){
 const bad=Buffer.from(model)
 bad[2325+695+i]=v
 assert.throws(()=>new TinyVision(bad),/detail settings/)
}
const w=180,h=180,p=Uint8Array.from({length:w*h*4},(_,i)=>(i*7+(i>>3))%256)
const saved=p.slice()
for(const opts of [{fast:true},{extended:false}])
 for(const t of [.7,-20]){
  const args={...opts,threshold:t,masks:false}
  assert.deepEqual(net.run(p,w,h,args),old.run(p,w,h,args))
 }
const left={label:'person',x:13,y:15,w:38,h:127,score:3}
const right={...left,x:60,y:17,score:-.6}
const ctx={p,w,h,base:[left],normal:[right],wide:[],views:[[right],[right]]}
const X=detailFeatures(p,w,h,right,1,ctx)
assert.equal(X.length,611)
assert.ok(X.every(Number.isFinite))
assert.ok(Number.isFinite(detailScore(X,weights)))
// Exercise all three signed blocks, including the boundary indices.
const test=Buffer.alloc(627),values=new Array(611).fill(0)
for(const i of [50,51,498,499,610]){test.writeInt8(-2,i);values[i]=1}
for(const [i,x] of [[611,.5],[615,1],[619,2],[623,3]])test.writeFloatLE(x,i)
assert.equal(detailScore(values,test),-10)
const extras=[{...right},{...right},{...right}]
rankContext(extras,1,2,ctx.normal,[],ctx.views,ctx.base,p,w,h,score)
assert.deepEqual(extras[0],right)
assert.notEqual(extras[1].score,right.score)
assert.notEqual(extras[2].score,right.score)
let calls=0
replaceView(()=>{calls++;return [left,right,{...right,x:62},{...right,x:-36}]})
const scans={border:[],zoom:[]}
assert.deepEqual(recoverPeople(null,{...ctx,base:[]},scans,weights,cfg),[])
assert.deepEqual(recoverPeople(null,{...ctx,w:2000,h:1000},scans,weights,cfg),[])
assert.equal(calls,0)
// A constant positive score still cannot duplicate the anchor, count the
// same person twice or invent a box with only a sliver in the image.
const constant=Buffer.alloc(627)
constant.writeFloatLE(1,623)
const recovered=recoverPeople(null,ctx,scans,constant,cfg)
assert.equal(calls,1)
assert.equal(recovered.length,1)
assert.equal(recovered[0].x,right.x)
assert.deepEqual(p,saved)
console.log('OK v12 classifier format, cropped proposals, duplicates, area and playback guards')
