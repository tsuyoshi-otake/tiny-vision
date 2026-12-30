'use strict'
// Exercise the overlap gates and display controls without running any grid.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=process.env.TV_ROOT||path.resolve(__dirname,'..')
const src=fs.readFileSync(root+'/release/tiny-vision-5k-v22.js','utf8')
const bytes=fs.readFileSync(root+'/release/vision-5k-v22.bin')
const {TinyVision,recoverPeople}=Function('module',src+`
 scanPyramid=()=>[[],[]]
 scalePeaks=()=>[]
 voteSize=b=>b
 keepBase=()=>true
 detailView=()=>{throw Error('unexpected extra scan')}
 return {TinyVision,recoverPeople}`)()
const model=new TinyVision(bytes)
for(const v of [0,41,255]){
 const copy=Buffer.from(bytes)
 copy[copy.length-103]=v
 assert.throws(()=>new TinyVision(copy),/empty-scene margin/)
}
const box=(x,score=-.1)=>({x,y:10,w:20,h:50,score,label:'person'})
// No base, no grid pass. An empty source should return no proposal.
const ctx={base:[],w:320,h:240,normal:[],wide:[],views:[[],[]]}
assert.deepEqual(recoverPeople(model.person,ctx,{},model.coverage.subarray(133),
 model.coverage.subarray(760),()=>assert.fail('unexpected candidate')),[])
let calls=0,occupied=false
model.person.detect=(p,w,h,t,min,fast,c,collect)=>{
 if(!collect)return []
 calls++
 collect(box(10),-.4)
 collect(box(12),-.2)
 collect(box(50),-.4001)
 collect(box(80),-.4)
 collect(box(120),.15)
 if(occupied)return [box(160,1.5)]
 return [box(10,.3),box(50,.2)]
}
const run=(opts,w=320,h=240)=>model.run(new Uint8Array(w*h*4),w,h,opts)
const all=run({threshold:0})
assert.deepEqual(all.map(b=>b.x),[120,12,80,50])
for(const threshold of [.7,.8,1.2,1.5]){
 assert.deepEqual(run({threshold}),all.filter(b=>b.score>=threshold))
}
occupied=true
assert.deepEqual(run({}).map(b=>b.x),[160])
assert.deepEqual(run({extended:false}),[])
assert.deepEqual(run({minHeight:65}),[])
assert.deepEqual(run({},1201,1000),[])
assert.equal(calls,6)
console.log('Empty-frame fallback and threshold controls OK')
