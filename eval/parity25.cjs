// Run with node eval/parity25.cjs. Requires only the two standalone releases.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const dir=path.join(__dirname,'..','release')
function release(version){
 const file=path.join(dir,'tiny-vision-5k-v'+version+'.js')
 const bytes=fs.readFileSync(path.join(dir,'vision-5k-v'+version+'.bin'))
 const read=expression=>Function('module',fs.readFileSync(file,'utf8')+'\n;return '+expression)()
 return {Model:require(file),bytes,read}
}
const old=release(24),current=release(25)
assert.equal(old.bytes.length,4917)
assert.equal(current.bytes.length,4805)

// Use v24's own adaptive decoder, then read the five Rice streams here.
// The bit strings are LSB-first. Each scale/bias tail is copied verbatim.
const legacy=old.read('expand21')(old.bytes.subarray(0,-196))
assert.equal(legacy.length,4977)
function rice(start,end,n,tail){
 const block=legacy.subarray(start,end)
 const bits=Array.from(block.subarray(0,-tail),v=>v.toString(2).padStart(8,'0').split('').reverse().join('')).join('')
 const result=Buffer.alloc(n+tail)
 let pos=0
 for(let i=0;i<n;i++){
  const stop=bits.indexOf('1',pos)
  assert.ok(stop>=pos&&stop-pos<=7&&stop+6<=bits.length)
  const low=parseInt(bits.slice(stop+1,stop+6).split('').reverse().join(''),2)
  const z=(stop-pos)*32+low
  result.writeInt8(z%2?-(z+1)/2:z/2,i)
  pos=stop+6
 }
 assert.match(bits.slice(pos),/^0{0,7}$/)
 result.set(block.subarray(-tail),n)
 return result
}
const expected=Buffer.concat([
 legacy.subarray(0,2393),rice(2393,2943,611,16),legacy.subarray(2943,4124),
 rice(4124,4267,153,12),rice(4267,4408,153,12),rice(4408,4761,360,12),
 legacy.subarray(4761,4849),rice(4849,4973,135,8),legacy.subarray(4973),
 old.bytes.subarray(-196)
])
assert.equal(expected.length,5334)
const expand=current.read('expand25'),bytes=current.bytes
const slice=new Uint8Array(bytes.length+13).subarray(7,7+bytes.length)
slice.set(bytes)
assert.deepEqual(Buffer.from(expand(slice)),expected)

// Test decoder framing as well as the public constructor's exact-length check.
for(const bad of [null,bytes.buffer,new Uint16Array(bytes.length),old.bytes,expected,
                  bytes.subarray(1),Buffer.concat([bytes,Buffer.of(0)])])
 assert.throws(()=>new current.Model(bad),/Invalid TinyVision weights/)
assert.throws(()=>expand(bytes.subarray(0,7)),/Invalid compact weights/)
assert.throws(()=>expand(bytes.subarray(0,-1)),/Truncated compact weights/)
assert.throws(()=>expand(Buffer.concat([bytes,Buffer.of(0)])),/Invalid compact weight stream/)
function damage(at,pattern){
 const bad=Buffer.from(bytes)
 bad[at]^=1
 assert.throws(()=>new current.Model(bad),pattern)
}
const zero=Buffer.from(bytes)
zero.writeUInt32LE(0)
assert.throws(()=>new current.Model(zero),/Invalid compact state/)
damage(4,/Invalid compact checksum/)
for(const i of [8,bytes.length>>1,bytes.length-1])damage(i,/Invalid (compact|grid)|Truncated compact/)

const a=new old.Model(old.bytes),b=new current.Model(slice)
const raw=view=>Buffer.from(view.buffer,view.byteOffset,view.byteLength)
for(const key of ['coverage','headWeights','config','fine','peaks','verifier','guard','peerWeights','scene','video','pair'])
 assert.deepEqual(raw(b[key]),raw(a[key]),key)
assert.deepEqual(b.rank,a.rank)
assert.equal(b.emptyMargin,a.emptyMargin)
assert.deepEqual(slice,new Uint8Array(bytes))

// Silhouettes exercise regular photo detections. The low threshold also
// exposes weak predictions, so tracking parity cannot pass on empty arrays.
const w=288,h=144
const pixels=Uint8Array.from({length:w*h*4},(_,i)=>{
 if(i%4===3)return 255
 const x=(i>>2)%72-36,y=Math.floor((i>>2)/w)-12
 const head=x*x+(y-9)**2<85,torso=Math.abs(x)<16&&y>=17&&y<68
 const legs=Math.abs(Math.abs(x)-7)<5&&y>=66&&y<120
 return head||torso||legs?40:210
})
let checks=0
function compare(options){
 const before=a.run(pixels.slice(),w,h,options)
 const after=b.run(pixels.slice(),w,h,options)
 assert.deepEqual(after,before,JSON.stringify(options))
 checks++
 return after
}
assert.ok(compare({}).length>0)
for(const options of [{threshold:1.2},{verify:false},{verify:'support'},{extended:false,threshold:-20},
                      {minHeight:48,threshold:-20},{fast:true},{fast:true,crowds:false}])compare(options)
for(const crowds of [true,false]){
 a.reset();b.reset()
 const frame=time=>compare({fast:true,crowds,threshold:-20,time})
 const first=frame(0)
 assert.ok(first.length>0)
 assert.ok(frame(.1).some(d=>d.trail.length===2))
 assert.deepEqual(frame(0),first)
}
console.log('OK: 5334 identical expanded bytes, corrupt streams rejected,',checks,'photo/video comparisons')
