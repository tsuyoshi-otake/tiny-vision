// Run directly with Node. Only the shipped modules, binary components and
// small synthetic RGBA buffers are needed. This script never writes a file.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const root=path.resolve(__dirname,'..')
const read=name=>fs.readFileSync(path.join(root,name))
const bundle='release/tiny-vision-5k-v22.js'
const code=read(bundle).toString()
const TinyVision=require(path.join(root,bundle))
const model=read('release/vision-5k-v22.bin')
const pack21=require('../pack21.cjs')
const expanded=Buffer.from(pack21.expand21(model.subarray(0,-106)))
const repack=buf=>Buffer.concat([pack21(buf),model.subarray(-106)])
const [stage,packed,score,detail]=['stage','post','score','detail'].map(k=>read('person/'+k+'.bin'))
const post=packed.subarray(0,-7)
const previous=read('release/vision-5k-v13.bin')
const legacy=read('release/vision-5k-v12.bin')
const Previous=require('../release/tiny-vision-5k-v13.js')
const v13=new Previous(previous)
assert.equal(post.length,360)
assert.equal(previous.length,3045)
assert.ok(model.length>previous.length&&model.length<=5000)
assert.deepEqual(expanded.subarray(0,2393),previous.subarray(0,2393))
assert.deepEqual(Buffer.concat([stage,packed]),read('person/detector.bin'))
assert.deepEqual(expanded.subarray(0,2247),Buffer.concat([stage,post]))
assert.equal(legacy.length,3545)
assert.deepEqual(expanded.subarray(0,2393),legacy.subarray(0,2393))
assert.deepEqual(expanded.subarray(2325,2393),score)
assert.deepEqual(expanded.subarray(2393,2943),require('../pack-rank.cjs')(detail,16))
assert.deepEqual(previous.subarray(3020),legacy.subarray(3020,-500))
assert.doesNotMatch(code,/CarDetector|Portrait|\bcars\b|HumanMask|contourEvidence|contourRank|\.strength\b/)

// Evaluate the browser branch once without WebAssembly to exercise fallback.
const expose=Function('module','WebAssembly',code+'\n;return {TinyVision,expandDetector,readWeights}')
const {TinyVision:Fallback,expandDetector,readWeights}=expose(undefined,undefined)
const {raw,length}=expandDetector(expanded)
assert.equal(length,stage.length)
assert.equal(raw.length,2035)
assert.deepEqual(expandDetector(stage),{raw,length})
assert.throws(()=>readWeights(raw.subarray(1)),/2035/)
assert.throws(()=>expandDetector(stage.subarray(0,11)),/Truncated detector/)
assert.throws(()=>expandDetector(stage.subarray(0,-1)),/Truncated weights/)
for(const x of [null,{},new ArrayBuffer(model.length),new Uint16Array(model.length),
                 new Uint8Array(999),new Uint8Array(5001)])
 assert.throws(()=>new TinyVision(x),/Invalid TinyVision weights/)
for(const n of [0,1,119,120,239,241,359,361]){
 const bad=Buffer.concat([stage,Buffer.alloc(n),expanded.subarray(2247)])
 assert.throws(()=>new TinyVision(bad),/Bad patch weights|Invalid TinyVision weights|exceeds size limit/)
}
for(const x of [model.subarray(0,-1),Buffer.concat([model,Buffer.alloc(1)])])
 assert.throws(()=>new TinyVision(x),/Bad patch weights|Invalid TinyVision weights|exceeds size limit/)
const broken=Buffer.from(model)
broken[4]^=1
assert.throws(()=>new TinyVision(broken),/Invalid compact checksum/)
for(const [ix,value,pattern] of [[2255,0,/Invalid size reference/],[2247,1,/Invalid grid parameters/],[2275,0,/Invalid coverage settings/],[2283,0,/Invalid context settings/],[2284,0,/Invalid context settings/]]){
 const bad=Buffer.from(expanded)
 bad[ix]=value
 const rebuilt=repack(bad)
 // Changing a field may change the encoded size. Test the expanded
 // validation in all cases using the same runtime constructor.
 const Inspect=Function('module',code.replace('input.length!==4827','input.length!=='+rebuilt.length)+';return TinyVision')()
 assert.throws(()=>new Inspect(rebuilt),pattern)
}
// Header/length validation does not authenticate arbitrary learned values.
// A valid threshold byte is accepted and affects only the corresponding field.
const changed=Buffer.from(expanded)
changed[length+post.length-2]^=1
const tuned=new TinyVision(repack(changed))
assert.equal(tuned.person.head.threshold,(changed[length+post.length-2]-128)/100)

// Unaligned slices must decode identically in a browser and in Node.
const a=new TinyVision(model),b=new Fallback(model)
assert.equal(b.person.net.wasm,undefined)
const offset=new Uint8Array(model.length+11).subarray(7,7+model.length)
offset.set(model)
const unaligned=new TinyVision(offset)
assert.deepEqual([...a.person.mix],[...expanded.subarray(2247,2254)])
assert.deepEqual([...a.person.calibration],[...expanded.subarray(2254,2260)])
assert.deepEqual([...a.coverage.subarray(0,v13.coverage.length)],[...previous.subarray(2260)])
for(const net of [a,b,unaligned]){
 for(const obj of [net,net.person,net.person.head]){
  assert.ok(!('mask' in obj))
  assert.ok(!('strength' in obj))
 }
}
for(const older of [legacy,previous])
 assert.throws(()=>new TinyVision(older),/Invalid TinyVision weights/)
assert.ok(!('car' in a)&&!('portrait' in a))
assert.throws(()=>new TinyVision(read('release/vision-3k-v8.bin')),/Invalid TinyVision weights/)
assert.equal(a.person.head.units.length,(post.length-120)/60)
assert.equal(a.person.head.threshold,(post.at(-2)-128)/100)
// The final patch-head byte is reserved.
const reserved=Buffer.from(expanded)
reserved[length+post.length-1]^=255
const altered=new TinyVision(repack(reserved))
assert.deepEqual(altered.person.head,a.person.head)
assert.deepEqual(unaligned.person.head,a.person.head)
assert.deepEqual(a.person.net.conv,unaligned.person.net.conv)
assert.deepEqual(a.person.net.head,unaligned.person.net.head)

const px=new Uint8Array(4)
for(const args of [[px,0,1],[px,-1,-1],[new Uint8Array(3),1,1],[new Uint8Array(5),1,1],
                   [px,1,1,{minHeight:23}],[px,1,1,{minHeight:NaN}]]){
 assert.throws(()=>a.run(...args),/Invalid input/)
}
assert.deepEqual(a.run(px,1,1),[])
assert.deepEqual(a.run(px,1,1,{cars:true,minHeight:24}),[])

let seed=565
const w=83,h=101
const image=Uint8Array.from({length:4*w*h},()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)>>>24))
const saved=image.slice()
const valid=(d,label)=>d.label===label&&d.w>0&&d.h>0&&[d.x,d.y,d.w,d.h,d.score].every(Number.isFinite)
function close(x,y,title){
 assert.ok(Number.isFinite(x)&&Number.isFinite(y)&&Math.abs(x-y)<2e-4*Math.max(1,Math.abs(x)),title)
}
const rawA=a.person.raw(image,w,h),rawB=b.person.raw(image,w,h)
assert.ok(rawA.length>0)
assert.equal(rawA.length,rawB.length)
for(let i=0;i<rawA.length;i++){
 const d=rawA[i],e=rawB[i]
 for(const key of ['x','y','w','h','s','score'])close(d[key],e[key],key)
 assert.equal(d.f.length,12)
 for(let k=0;k<12;k++)close(d.f[k],e.f[k],'cell feature')
}
const detections=a.run(image,w,h,{threshold:-20})
assert.ok(detections.length>0)
const basic={threshold:-20,extended:false}
const original=v13.run(image,w,h,basic)
assert.ok(original.length>0&&original.length<=15*v13.person.mix[0])
assert.deepEqual(a.run(image,w,h,basic),original,'disabling the extra passes retains the original photo path')
assert.ok(detections.every((d,i)=>valid(d,'person')&&!('mask'in d)&&(!i||d.score<=detections[i-1].score)))
const fallback=b.run(image,w,h,{threshold:-20})
assert.equal(fallback.length,detections.length)
assert.ok(fallback.every(d=>!('mask' in d)))
assert.deepEqual(altered.run(image,w,h,{threshold:-20}),detections)
for(let i=0;i<fallback.length;i++)
 for(const k of ['x','y','w','h','score'])close(detections[i][k],fallback[i][k],'final '+k)
for(let threshold of [.7,1.2,detections[0].score-.001,detections[0].score+1])
 assert.deepEqual(a.run(image,w,h,{threshold}),detections.filter(q=>q.score>=threshold))
const threshold=detections[0].score-.001
const people=a.run(image,w,h,{threshold})
assert.ok(people.length)
assert.ok(people.every(d=>!('mask' in d)))
// An old caller passing a mask option still gets detections only.
assert.deepEqual(a.run(image,w,h,{threshold,masks:true}),people)
assert.deepEqual(a.run(image,w,h,{people:false}),[])
assert.deepEqual(a.run(image,w,h,{minHeight:2*h}),[])
assert.deepEqual(a.run(image,w,h,{threshold,cars:true}),people)
const fastOptions={fast:true,threshold:-20}
const fast=a.run(image,w,h,fastOptions)
const oldFast=v13.run(image,w,h,fastOptions)
assert.ok(oldFast.length>0&&oldFast.length<=15)
assert.deepEqual(oldFast,v13.person.combine([v13.person.single(image,w,h,-1.7,64)],h,-20))
assert.ok(fast.length>0)
assert.ok(fast.every((d,i)=>valid(d,'person')&&!('mask' in d)&&(!i||d.score<=fast[i-1].score)))
assert.deepEqual(fast,unaligned.run(image,w,h,fastOptions))
const fastFallback=b.run(image,w,h,fastOptions)
assert.equal(fastFallback.length,fast.length)
for(let i=0;i<fast.length;i++)
 for(const k of ['x','y','w','h','score'])close(fast[i][k],fastFallback[i][k],'fast '+k)
assert.deepEqual(a.run(image,w,h,{fast:true}),fast.filter(q=>q.score>=.7))
assert.deepEqual(a.run(image,w,h,fastOptions),fast)
assert.deepEqual(a.run(image,w,h,{threshold}),people,'scratch reuse must not change detections')
// Force more than 60 tied maxima to check stable raster ordering.
const cells=Function(code+';return cells')()
const z=new Float32Array(5*100)
z.fm=new Float32Array(12*100)
z[99*5]=1
assert.deepEqual(cells(z,18,6).map(b=>b.k),[99,...Array.from({length:59},(_,i)=>i)])
assert.deepEqual(image,saved,'run must not mutate its RGBA input')

// Check runtime wiring, then use known trajectories for assignment and expiry.
const frame=a.run(image,w,h,{threshold,time:0})
assert.ok(frame.every(d=>!('mask' in d)))
assert.equal(frame[0].id,1)
assert.equal(frame[0].trail.length,1)
assert.ok(!('id' in a.run(image,w,h,{threshold})[0]))
a.reset()
const at=(x,label='person')=>({x,y:10,w:20,h:40,score:1,label})
const update=(t,...boxes)=>a.tracker.update(boxes,t)
assert.deepEqual(update(0,at(0),at(80)).map(d=>d.id),[1,2])
assert.deepEqual(update(.1,at(79),at(1)).map(d=>d.id),[2,1])
assert.equal(update(.1,at(1))[0].trail.length,2)
assert.equal(update(.2,at(1,'car'))[0].id,3)
assert.equal(update(1.4,at(1))[0].id,4)
assert.equal(update(0,at(1))[0].id,1)
let last
for(let j=1;j<=25;j++)last=update(j/10,at(1))[0]
assert.equal(last.id,1)
assert.equal(last.trail.length,20)
a.reset()
assert.deepEqual(a.tracker.a,[])
console.log('OK v22',model.length,'bytes, stage',length,'post',post.length,
            a.person.net.wasm?'WASM + JS':'JS fallback','people, fast mode, tracking')
