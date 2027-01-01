'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {test}=require('node:test'),{crc32}=require('node:zlib')
const read=p=>fs.readFileSync(path.join(__dirname,p))
const base=read('../../release/vision-5k-v26.bin'),model=read('vision-5k-v26.5.bin')
const pack=require('./pack.cjs'),{policy}=JSON.parse(read('../sprint/results/search.json'))
const Old=require('../sprint/tiny-vision-5k-v26.4.js'),Next=require('./tiny-vision-5k-v26.5.js')
const oldJS=read('../sprint/tiny-vision-5k-v26.4.js').toString()
const newJS=read('tiny-vision-5k-v26.5.js').toString()
function expose(js){
 const end='return {decode,run,transformed,support}'
 assert.equal(js.split(end).length,2)
 return Function('module',js.replace(end,'return {decode,photoOrder}')+';return photoMix')({})
}
const old=expose(oldJS),next=expose(newJS)
const decode=b=>next.decode(b).policy
function seal(b){b.writeUInt32LE(crc32(b.subarray(0,4996)),4996);return b}
const choice=(b,w,h,p)=>next.photoOrder(p,w,h,decode(b))

test('lossless layout and same model after startup, including views with nonzero offsets',()=>{
 assert.equal(model.length,5000)
 assert.deepEqual(pack(base,policy,128),model)
 assert.equal(model.toString('hex',4865,4869),'1a749cb4')
 for(const [a,b] of [[0,4805],[4809,4839],[4869,4996]])assert.deepEqual(base.subarray(a,b),model.subarray(a,b))
 const offset=Buffer.concat([Buffer.alloc(13),model]).subarray(13)
 for(const buf of [model,offset,Uint8Array.from(model)]){
  const {policy:rule,...rest}=new Next(buf).mix
  assert.deepEqual(rest,new Old(base).mix)
  assert.deepEqual(rule,{cut:26,dx:1,dy:0,shift:7,left:policy.left,right:policy.right})
 }
 assert.throws(()=>new Next(base),/T27H/)
 assert.throws(()=>new Old(model),/T27M/)
 assert.throws(()=>new Next(model.subarray(1)))
 assert.throws(()=>new Next(Buffer.concat([model,Buffer.of(0)])))
 assert.equal(new Next(model.subarray(0,4805)).mix,null)
})
test('all 240 setting bits protected by CRC, invalid encodings rejected even after re-sealing',()=>{
 for(let i=0;i<240;i++){
  const b=Buffer.from(model)
  b[4839+(i>>3)]^=1<<(i&7)
  assert.throws(()=>decode(b),/checksum/)
 }
 for(const [i,x] of [[4867,0],[4868,255],[4866,112],[4866,124]]){
  const b=Buffer.from(model);b[i]=x
  assert.throws(()=>decode(seal(b)),/Invalid T27H/)
 }
 const bad=Buffer.from(model)
 bad.writeUInt16LE(0x77ff,4865)
 assert.throws(()=>decode(seal(bad)),/feature/)
 for(const patch of [{cut:1021},{cut:-1},{left:[1,2,3,3]},{feature:'unsupported'}])
  assert.throws(()=>pack(base,{...policy,...patch},128))
 assert.throws(()=>pack(base,policy,100))
})
test('threshold, direction and both branches actually come from bytes, without rebuilding JS',()=>{
 const p=Buffer.alloc(16)
 for(const value of [0,25,26,27,255]){
  p[4]=value
  assert.deepEqual(choice(model,2,2,p),value<=26?policy.left:policy.right)
 }
 const alternate={cut:45,feature:'vertical',left:[2,4,1,3],right:[3,1,4,2]}
 const updated=pack(base,alternate,32)
 assert.equal(decode(updated).shift,5)
 for(const value of [26,27,45,46]){
  p[8]=value
  assert.deepEqual(choice(updated,2,2,p),value<=45?alternate.left:alternate.right)
 }
 for(let i=0;i<4;i++){
  const newRule={...policy,cut:60,feature:'vertical',left:alternate.left,right:alternate.right}
  const b=pack(base,newRule,128),changed=Buffer.from(model)
  changed[4865+i]=b[4865+i]
  assert.notDeepEqual(decode(seal(changed)),decode(model))
 }
 assert(!newJS.includes('[1,4,2,3]')&&!newJS.includes('[1,2,4,3]'))
})
test('10,000 synthetic images agree with v26.4, including single-pixel edges',()=>{
 const rule=decode(model)
 let seed=357,both=new Set()
 const rand=()=>seed=(Math.imul(seed,1664525)+1013904223)>>>0
 for(let i=0;i<10000;i++){
  const w=1+rand()%73,h=1+rand()%68,p=new Uint8Array(4*w*h)
  for(let j=0;j<p.length;j++)p[j]=(rand()>>>24)>>(i%7)
  const answer=next.photoOrder(p,w,h,rule)
  both.add(answer.join())
  assert.deepEqual(answer,old.photoOrder(p,w,h))
 }
 assert.equal(both.size,2)
})
test('all admissible packed fields round-trip on 1024 valid configurations',()=>{
 for(let i=0;i<1024;i++){
  const b=Buffer.from(base)
  b[4839]=i&1?37:74;b[4840]=1+i%60;b[4841]=1+i%64
  for(let j=0;j<4;j++){
   const t=4842+j*5
   b[t]=1+(i+j)%255;b[t+1]=1+(i*7+j)%255;b[t+2]=(i+j)%51
   b[t+3]=24+(i+j)%41
   b[t+4]=2*(1+(i+3*j)%(j<2?127:100))+(i&1)
  }
  for(const j of [4862,4863,4864,4867])b[j]=i%100+1
  b[4865]=i%255+1;b[4866]=i%256;b[4868]=(i&127)|1
  const {policy:unused,...actual}=next.decode(pack(seal(b),policy,128))
  assert.deepEqual(actual,old.decode(b))
 }
})
test('shared workers never reuse previous pixels or modify the caller buffer',async()=>{
 const sharp=require('sharp'),errors=[]
 const {data,info:{width,height}}=await sharp(read('../../samples/station.webp'))
  .resize(256,256,{fit:'inside'}).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const reference=new Old(base),pixels=Buffer.from(data),blank=Buffer.alloc(data.length)
 const boxes=reference.run(pixels,width,height)
 assert(boxes.length>0)
 assert.deepEqual(reference.run(blank,width,height),[])
 const pool=require('./shared-pool.cjs').createPool(model,{threads:8,onError:e=>errors.push(e.message)})
 try{
  for(const frame of [pixels,blank,pixels]){
   data.set(frame)
   assert.deepEqual(await pool.run(data,width,height),frame===blank?[]:boxes)
   assert.deepEqual(data,frame)
  }
  assert.deepEqual(errors,[])
 }finally{await pool.close()}
})
