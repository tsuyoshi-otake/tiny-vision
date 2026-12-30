'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const pack=require('../pack21.cjs')
const root=process.env.TV_ROOT||path.resolve(__dirname,'..')
const read=name=>fs.readFileSync(path.join(root,name))
const original=read('release/vision-5k-v20.bin')
const packed=pack(original)
assert.equal(packed.length,4721)
const rows=[]
const expanded=pack.expand21(packed,(row,start,size)=>{
 assert.equal(row,rows.length)
 assert.equal(start,row?rows[row-1].end:0)
 assert.ok(size>0||row===18||row===23)
 rows.push({start,size,end:start+size})
})
assert.equal(rows.length,42)
assert.equal(rows.at(-1).end,packed.length)
assert.deepEqual(rows.map(r=>r.size),[
 8,345,402,391,384,130,139,30,207,107,1,1,12,18,35,68,550,24,
 0,162,45,41,15,0,305,291,82,65,15,143,141,353,17,4,1,4,54,2,1,116,8,4
])
assert.deepEqual(Buffer.from(expanded),original)
assert.deepEqual(pack(expanded),packed)
const TinyVision=require(path.join(root,'release/tiny-vision-5k-v20.js'))
const net=new TinyVision(expanded)
assert.deepEqual([...net.guard],[...original.subarray(-4)])

// The guard can be adjusted without recompressing. Keep its range checks
// in the runtime, since the checksum covers the fixed 4,973-byte prefix.
const tuned=Buffer.from(packed)
tuned[tuned.length-3]++
const alternate=pack.expand21(tuned)
assert.deepEqual(Buffer.from(alternate.subarray(0,-4)),original.subarray(0,-4))
assert.deepEqual([...new TinyVision(alternate).guard],[...tuned.subarray(-4)])
assert.deepEqual(pack(alternate),tuned)
alternate[4973]=0
assert.throws(()=>new TinyVision(alternate),/verification/)

// Exercise non-aligned browser slices and appended classifiers of varying length.
for(const n of [1,23,151,279]){
 const input=new Uint8Array(7+packed.length+n)
 input.set(packed,7)
 const frame=input.subarray(7)
 assert.deepEqual(Buffer.from(pack.expand21(frame.subarray(0,-n))),original)
 assert.throws(()=>pack.expand21(frame),/compact/)
}
for(const n of [0,4,11,12,19,271,1300,2377,4080,4716,4720])
 assert.throws(()=>pack.expand21(packed.subarray(0,n)),/compact/)
for(const r of rows.slice(0,-1)){
 if(!r.size)continue
 const broken=Buffer.from(packed)
 broken[r.start+Math.floor(r.size/2)]^=1
 assert.throws(()=>pack.expand21(broken),/compact/)
}
for(const invalid of [null,{},new Uint16Array(6),original.subarray(1)]){
 assert.throws(()=>pack(invalid))
 assert.throws(()=>pack.expand21(invalid))
}
console.log('Verified exact v20 reconstruction, 42 fields, adjustable guard and corrupt streams.')

// Test the public API with a forced negative logit. Give both secondary
// streams an exact match to control the mean support independently.
const released=read('release/vision-5k-v21.bin')
const code=read('release/tiny-vision-5k-v21.js')
const {TinyVision:Detector,keepBase}=Function('module',code+';return {TinyVision,keepBase}')()
const detector=new Detector(released)
assert.deepEqual([...detector.guard],[60,20,2,170,75,100,30])
for(const [i,v] of [[0,0],[0,101],[1,0],[1,100],[2,101],[3,69],[4,23],[5,0],[6,0],[6,100]]){
 const corrupt=Buffer.from(released)
 corrupt[4717+i]=v
 assert.throws(()=>new Detector(corrupt),/Invalid verification settings/)
}
const image=new Uint8Array(180*200*4)
const box={x:65,y:40,w:40,h:90,score:1}
const peak=(b,score)=>[{b:{...b,score},x:Array(108).fill(0)}]
const check=(patch={},bScore=-2,aScore=-2,support=true)=>{
 const b={...box,...patch}
 return keepBase(detector,image,180,200,b,[b],[[],peak(b,bScore),peak(b,aScore),[]],support)
}
const head=new DataView(detector.headWeights.buffer,detector.headWeights.byteOffset,372)
head.setFloat32(368,-10,true)
detector.verifier=new DataView(new ArrayBuffer(143))
detector.verifier.setFloat32(135,1,true)
detector.verifier.setFloat32(139,-10,true)
assert.equal(check(),false)
assert.equal(check({h:75}),false)
assert.equal(check({h:74},-2,-2,false),false)
for(const tweak of [{h:74},{x:0},{x:140},{y:0},{y:110},{h:120},{score:1.70}])
 assert.equal(check(tweak),true)
assert.equal(check({},-1.5,-.5),true)
assert.equal(check({},-1.5,-.5,false),false)
assert.equal(check({},-.51,-1.5),false)
head.setFloat32(368,.81,true)
assert.equal(check(),true)
assert.equal(check({},-2,-2,false),false)
head.setFloat32(368,.79,true)
assert.equal(check(),false)
detector.verifier.setFloat32(139,-.85,true)
assert.equal(check(),false)
assert.equal(check({},-2,-2,false),true)
detector.verifier.setFloat32(139,-.84,true)
assert.equal(check(),true)
console.log('Verified v21 protection by size, edges, head and cross-grid support.')
