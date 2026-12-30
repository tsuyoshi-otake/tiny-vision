const fs=require('node:fs'),assert=require('node:assert/strict')
const impl=fs.readFileSync('demo/still.js','utf8')
const factory=Function(impl+';return frameDetector')()
const inWorker=Function('return ('+factory.toString()+')')()
for(const create of [factory,inWorker]){
 let calls=0
 const fake={
  run(data,w,h,opts){
   assert.equal(opts.time,null)
   calls++
   return [1.4,.75,-.2].filter(score=>score>=opts.threshold)
    .map(score=>({x:data[0],score}))
  }
 }
 const predict=create(fake)
 const run=(threshold,opts={},revision=1)=>predict({data:[revision],width:1,height:1},
   {threshold,extended:true,fast:false,time:5,...opts},revision,-.4)
 const first=run(.7)
 assert.equal(first.reused,false)
 assert.equal(first.boxes.length,2)
 first.boxes[0].x=99
 const strict=run(1.2)
 assert.equal(strict.reused,true)
 assert.equal(strict.boxes.length,1)
 assert.equal(strict.boxes[0].x,1)
 assert.equal(run(-.4).boxes.length,3)
 assert.deepEqual(run(.75).boxes.map(b=>b.score),[1.4,.75])
 assert.equal(calls,1)
 assert.equal(run(.7,{extended:false}).reused,false)
 assert.equal(run(.7).reused,true)
 assert.equal(calls,2)
 // Identical dimensions and settings may refer to a different image.
 const next=run(.7,{},2)
 assert.equal(next.reused,false)
 assert.equal(next.boxes[0].x,2)
 assert.equal(run(.7,{fast:true},2).reused,false)
 assert.equal(run(.7,{fast:true},2).reused,false)
 assert.equal(run(.7,{},2).reused,false)
 assert.equal(calls,6)
 assert.equal(run(.7,{verify:false},2).reused,false)
 assert.equal(run(.7,{verify:true},2).reused,true)
 assert.equal(run(.7,{verify:false},2).reused,true)
 assert.equal(calls,7)
 assert.equal(run(.7,{verify:'support'},2).reused,false)
 assert.equal(run(.7,{verify:true},2).reused,true)
 assert.equal(run(.7,{verify:'support'},2).reused,true)
 assert.equal(calls,8)
}
console.log('OK photo and pause cache, thresholds, new media and live-frame invalidation')
