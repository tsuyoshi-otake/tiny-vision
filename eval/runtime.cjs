// Run directly with Node. Only the shipped v8 module, binary components and
// small synthetic RGBA buffers are needed. This script never writes a file.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const root=path.resolve(__dirname,'..')
const read=name=>fs.readFileSync(path.join(root,name))
const bundle='release/tiny-vision-3k-v8.js'
const code=read(bundle).toString()
const TinyVision=require(path.join(root,bundle))
const model=read('release/vision-3k-v8.bin')
const [stage,packed,mask,car,portrait]=['person/stage','person/post','mask/mask','car/car','portrait/portrait'].map(k=>read(k+'.bin'))
const post=packed.length%60===7?packed.subarray(0,-7):packed
const tail=Buffer.concat([mask,car,portrait])
assert.ok([240,360].includes(post.length),'unrecognized v8 post head')
assert.deepEqual([mask.length,car.length,portrait.length],[496,200,76])
assert.equal(model.length,stage.length+packed.length+772)
assert.ok(model.length<=3070)
assert.deepEqual(Buffer.concat([stage,packed]),read('person/detector.bin'))
assert.deepEqual(model,Buffer.concat([stage,packed,tail]))

// Evaluate the browser branch once without WebAssembly to exercise fallback.
const expose=Function('module','WebAssembly',code+'\n;return {TinyVision,expandDetector,readWeights}')
const {TinyVision:Fallback,expandDetector,readWeights}=expose(undefined,undefined)
const {raw,length}=expandDetector(model)
assert.equal(length,stage.length)
assert.equal(raw.length,2035)
assert.deepEqual(expandDetector(stage),{raw,length})
assert.throws(()=>readWeights(raw.subarray(1)),/2035/)
assert.throws(()=>expandDetector(stage.subarray(0,11)),/Truncated detector/)
assert.throws(()=>expandDetector(stage.subarray(0,-1)),/Truncated weights/)
for(const x of [null,{},new ArrayBuffer(model.length),new Uint16Array(model.length),
                 new Uint8Array(999),new Uint8Array(3071)])
 assert.throws(()=>new TinyVision(x),/Invalid TinyVision weights/)
for(const n of [0,1,119,120,239,241,359,361]){
 const bad=Buffer.concat([stage,Buffer.alloc(n),tail])
 assert.throws(()=>new TinyVision(bad),/Bad patch weights|Invalid TinyVision weights|exceeds size limit/)
}
for(const x of [model.subarray(0,-1),Buffer.concat([model,Buffer.alloc(1)])])
 assert.throws(()=>new TinyVision(x),/Bad patch weights|Invalid TinyVision weights|exceeds size limit/)
for(const [ix,value,pattern] of [[0,0,/Invalid rANS table/],[model.length-76,0,/Invalid portrait model/]]){
 const bad=Buffer.from(model)
 bad[ix]=value
 assert.throws(()=>new TinyVision(bad),pattern)
}
// Header/length validation does not authenticate arbitrary learned values.
// A valid threshold byte is accepted and affects only the corresponding field.
const changed=Buffer.from(model)
changed[length+post.length-2]^=1
const tuned=new TinyVision(changed)
assert.equal(tuned.person.head.threshold,(changed[length+post.length-2]-128)/100)

// Exercise both supported post layouts in memory. Only the extra hidden units
// differ. Keep the patch head and all three trailing components byte-identical.
const a=new TinyVision(model),b=new Fallback(model)
assert.equal(b.person.net.wasm,undefined)
const offset=new Uint8Array(model.length+11).subarray(7,7+model.length)
offset.set(model)
const unaligned=new TinyVision(offset)
for(const n of [240,360]){
 const extra=n===360?post.subarray(0,120):Buffer.alloc(0)
 const other=Buffer.concat([stage,post.subarray(0,120),extra,post.subarray(-120),tail])
 if(other.length>3070){
  assert.throws(()=>new TinyVision(other),/Invalid TinyVision weights/)
  continue
 }
 const alt=new TinyVision(other)
 assert.equal(alt.person.head.units.length,(n-120)/60)
 for(const k of ['w','scale','gain','intercept','threshold','strength'])
  assert.deepEqual(alt.person.head[k],a.person.head[k],k)
 for(const k of ['mask','car','portrait'])assert.deepEqual(alt[k],a[k],k)
 assert.deepEqual(alt.person.net.head,a.person.net.head)
 assert.equal(alt.person.mask,alt.mask)
}
if(packed.length!==post.length)assert.deepEqual([...a.person.mix],[...packed.subarray(-7)])
assert.equal(a.person.head.units.length,(post.length-120)/60)
assert.equal(a.person.head.threshold,(post.at(-2)-128)/100)
assert.equal(a.person.strength,post.at(-1)/100)
assert.equal(a.person.head.strength,a.person.strength)
assert.deepEqual(unaligned.person.head,a.person.head)
for(const [part,bytes] of [['mask',mask],['car',car],['portrait',portrait]]){
 assert.deepEqual(a[part],new a[part].constructor(bytes),part+' boundary')
 assert.deepEqual(unaligned[part],a[part])
}
assert.deepEqual(a.person.net.conv,unaligned.person.net.conv)
assert.deepEqual(a.person.net.head,unaligned.person.net.head)

const px=new Uint8Array(4)
for(const args of [[px,0,1],[px,-1,-1],[new Uint8Array(3),1,1],[new Uint8Array(5),1,1],
                   [px,1,1,{minHeight:23}],[px,1,1,{minHeight:NaN}]]){
 assert.throws(()=>a.run(...args),/Invalid input/)
}
assert.throws(()=>a.portrait.predict(px,2,1),/Invalid RGBA/)
assert.deepEqual(a.run(px,1,1),[])
assert.deepEqual(a.run(px,1,1,{cars:true,minHeight:24}),[])
assert.equal(a.portrait.predict(px,1,1),a.portrait.bias)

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
const detections=a.run(image,w,h,{threshold:-20,masks:false})
assert.ok(detections.length>0&&detections.length<=15*(a.person.mix?.[0]||1))
assert.ok(detections.every((d,i)=>valid(d,'person')&&!('mask'in d)&&(!i||d.score<=detections[i-1].score)))
const fallback=b.run(image,w,h,{threshold:-20,masks:false})
assert.equal(fallback.length,detections.length)
for(let i=0;i<fallback.length;i++)
 for(const k of ['x','y','w','h','score'])close(detections[i][k],fallback[i][k],'final '+k)
for(let threshold of [.7,1.2,detections[0].score-.001,detections[0].score+1])
 assert.deepEqual(a.run(image,w,h,{threshold,masks:false}),detections.filter(q=>q.score>=threshold))
const threshold=detections[0].score-.001
const people=a.run(image,w,h,{threshold})
assert.ok(people.length)
for(const d of people){
 assert.ok(d.mask instanceof Uint8Array)
 assert.equal(d.mask.length,32*64)
 assert.ok(d.mask.every(x=>x===0||x===1))
 assert.deepEqual(d.mask,a.mask.predict(image,w,h,d))
}
assert.deepEqual(a.run(image,w,h,{people:false}),[])
assert.deepEqual(a.run(image,w,h,{minHeight:2*h}),[])
const cars=a.car.detect(image,w,h)
assert.deepEqual(a.run(image,w,h,{people:false,cars:true}),cars)
const lowCars=a.car.detect(image,w,h,-1e6)
assert.ok(lowCars.length&&lowCars.every(d=>valid(d,'car')))
assert.deepEqual(a.run(image,w,h,{threshold,cars:true}),[...people,...cars])
const portraitScore=a.portrait.predict(image,w,h)
assert.ok(Number.isFinite(portraitScore))
assert.equal(portraitScore,b.portrait.predict(image,w,h))
assert.deepEqual(image,saved,'run must not mutate its RGBA input')

// Check runtime wiring, then use known trajectories for assignment and expiry.
const frame=a.run(image,w,h,{threshold,time:0,masks:false})
assert.equal(frame[0].id,1)
assert.equal(frame[0].trail.length,1)
assert.ok(!('id' in a.run(image,w,h,{threshold,masks:false})[0]))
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
console.log('OK v8',model.length,'bytes, stage',length,'post',post.length,
            a.person.net.wasm?'WASM + JS':'JS fallback','people, masks, cars, portraits, tracking')
