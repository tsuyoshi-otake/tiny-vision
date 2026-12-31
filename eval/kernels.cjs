// The SIMD engine against plain JavaScript, and plain JavaScript against v25.2.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const root=path.join(__dirname,'..'),read=f=>fs.readFileSync(path.join(root,f))
const bytes=read('release/vision-5k-v25.bin'),old=read('release/tiny-vision-5k-v25.2.js').toString()
const src=read('release/tiny-vision-5k-v25.3.js').toString()
const names=['integral','layer','gridSize','strongest','hypotheses','rasterOf','dropView','patchDescriptor','patchVector','appearance','clipPerson',
 'wideViewSteps','zoomViewSteps','borderViewSteps','detailViewSteps','shifts','divisors','RECORD','KernelMemoryError']
const api=Function('module',src+';return {TinyVision,'+names+'}')({})
const Previous=require('../release/tiny-vision-5k-v25.2.js')
const model=new api.TinyVision(bytes),plain=new api.TinyVision(bytes,{simd:false}),previous=new Previous(bytes)
assert.ok(model.kernels,'WebAssembly SIMD is required for this test')
assert.equal(plain.kernels,null)
const {kernels}=model

let seed=7
const random=()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32
// Blurred noise with strong edges covers all orientations and flat areas.
function synthetic(w,h){
 const p=new Uint8Array(4*w*h),a=random()*3,b=random()*3
 for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++)for(let c=0;c<4;c++)
  p[i++]=c===3?255:128+90*Math.sin(x*.07*(a+c)+Math.cos(y*.05*b)*4)+(((x>>4)^(y>>5))&1?60*random():0)
 return p
}
const iou=(a,b)=>{
 const z=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
 return z/(a.w*a.h+b.w*b.h-z)
}
function near(a,b,limit,name){
 assert.equal(a.length,b.length,name)
 for(let i=0;i<a.length;i++)if(!(Math.abs(a[i]-b[i])<=limit))assert.fail(name+' '+i+': '+a[i]+' '+b[i])
}
// Every box has exactly one partner at IoU 0.99 and nearly the same score.
function sameBoxes(found,expected,name){
 assert.equal(found.length,expected.length,name)
 const free=new Set(found)
 for(const b of expected){
  const match=[...free].find(e=>iou(b,e)>=.99&&Math.abs(b.score-e.score)<=.03)
  assert.ok(match,name+' '+JSON.stringify(b))
  free.delete(match)
 }
}

const modes=[{},{fast:true},{fast:true,crowds:false},{fast:true,extended:true},{verify:'support'},{verify:false},{extended:false},{threshold:-10},{minHeight:32}]
async function photos(){
 const out=[]
 for(const key of ['crossing','qfront','station','rain']){
  const {data,info}=await sharp(path.join(root,'samples',key+'.webp')).resize({width:640,height:640,fit:'inside'}).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  out.push([key,data,info.width,info.height])
 }
 return out
}

function resampled(p,w,h){
 const c=plain.coverage,context=c.subarray(23)
 for(const [name,steps,...args] of [['wide',api.wideViewSteps,64,false,c],['zoom',api.zoomViewSteps,context],
   ['border',api.borderViewSteps,context.subarray(14)],['detail',api.detailViewSteps,c.subarray(760)]]){
  kernels.end()
  const expected=steps(null,p,w,h,...args).next()
  kernels.begin(p,w,h)
  const actual=steps(null,p,w,h,...args).next()
  assert.equal(actual.done,expected.done,name)
  if(actual.done)continue
  const a=actual.value,b=expected.value,pixels=kernels.bytes(a.p.pixels,4*a.w*a.h)
  assert.deepEqual([a.w,a.h],[b.w,b.h],name)
  for(let i=0;i<pixels.length;i++)if((i&3)<3&&pixels[i]!==b.p[i])assert.fail(name+' pixel '+i)
  api.dropView(a.p)
 }
}

function levels(p,w,h){
 const f=api.integral(p,w,h),nets=[model.person.net,...model.grids]
 kernels.begin(p,w,h)
 const raster=api.rasterOf(p)
 for(const [s,ox,oy,rows] of [[2.7,0,0,0],[3.2,0,0,0],[5.5,.5,-.5,0],[6,-.5,.25,0],[5,0,11,24],[8.35,.25,.5,0],[13.7,0,0,0],[29,.5,-.5,0]]){
  const size=api.gridSize(w,h,s,rows)
  if(size[0]<9||size[1]<15)continue
  const g=api.layer(f,w,h,s,p,ox,oy,...size),level={s,ox,oy,size}
  // A and B share two layers, A and the base network share three.
  const [base,A,B]=nets,[a,b,person]=kernels.scan(raster,level,[A,B,base])
  assert.deepEqual(kernels.scan(raster,level,[A,B,null]),[a,b,null])
  assert.deepEqual(kernels.scan(raster,level,[base,null,A]),[person,null,a])
  assert.deepEqual(kernels.scan(raster,level,[base,null,null]),[person,null,null])
  near(kernels.floats(raster.integral,f.length),f,0,'integral')
  for(const [k,z] of [person,a,b].entries()){
   // A histogram on a rounding boundary can move one input by one step.
   const e=api.strongest(nets[k].run(g)),count=e.length/api.RECORD
   assert.equal(z.length,e.length)
   const cells=new Map(Array.from({length:count},(_,i)=>[z[i*api.RECORD+5],i]))
   for(let i=0;i<count;i++){
    assert.ok(Math.abs(z[i*api.RECORD]-e[i*api.RECORD])<=.01,'score rank '+i)
    const j=cells.get(e[i*api.RECORD+5])
    if(j!==undefined)near(z.subarray(j*api.RECORD,(j+1)*api.RECORD),e.subarray(i*api.RECORD,(i+1)*api.RECORD),.02,'record')
    else assert.ok(e[i*api.RECORD]-e[(count-1)*api.RECORD]<=.01,'missing cell')
   }
  }
 }
}

function features(p,w,h){
 for(let k=0;k<60;k++){
  const bh=16+random()*h*1.2,bw=bh*(.2+random()*.6),x=random()*w-bw/2,y=random()*h-bh/2,box=()=>({x,y,w:bw,h:bh,cx:x+bw/2,cy:y+bh/2,xf:[1]})
  kernels.end()
  const expected=[api.patchDescriptor(p,w,h,box()),api.patchVector(p,w,h,box()),api.appearance(box(),p,w,h)]
  kernels.begin(p,w,h)
  const actual=[api.patchDescriptor(p,w,h,box()),api.patchVector(p,w,h,box()),api.appearance(box(),p,w,h)]
  for(const i of [0,1,2])near(actual[i],expected[i],3e-5,['descriptor','vector','appearance'][i])
 }
}

function compare(name,p,w,h){
 let boxes=0
 for(const opts of modes){
  const expected=previous.run(p,w,h,opts)
  assert.deepEqual(plain.run(p,w,h,opts),expected)
  sameBoxes(model.run(p,w,h,opts),expected,name+' '+JSON.stringify(opts))
  boxes+=expected.length
 }
 resampled(p,w,h)
 levels(p,w,h)
 features(p,w,h)
 return boxes
}

// Memory, fallbacks and interruptions, on one photo.
function lifetime(photo,w,h){
 const expected=plain.run(photo,w,h),fast=model.run(photo,w,h)
 assert.ok(expected.length>2)

 // Memory: the same buffer with new pixels, other array types, fractions.
 const reused=Uint8Array.from(photo)
 model.run(reused,w,h)
 reused.set(synthetic(w,h))
 assert.deepEqual(model.run(reused,w,h),model.run(reused.slice(),w,h))
 assert.equal(api.rasterOf(reused),null)
 for(const p of [new Uint8ClampedArray(photo),Buffer.from(photo)])assert.deepEqual(model.run(p,w,h),fast)
 const fractions=Float64Array.from(photo,x=>Math.min(255,x+.25))
 assert.deepEqual(model.run(fractions,w,h),plain.run(fractions,w,h))
 const size=kernels.code.memory.buffer.byteLength
 for(let i=0;i<5;i++)assert.deepEqual(model.run(photo,w,h),fast)
 assert.equal(kernels.code.memory.buffer.byteLength,size,'memory grows on every run')

 // A refused allocation at any point falls back to plain JavaScript.
 const {alloc}=kernels
 let calls=0
 kernels.alloc=function(n){calls++;return alloc.call(this,n)}
 model.run(photo,w,h)
 const total=calls
 assert.ok(total>20)
 for(const stop of [1,2,3,total>>1,total]){
  calls=0
  kernels.alloc=function(n){if(++calls===stop)throw new api.KernelMemoryError();return alloc.call(this,n)}
  assert.deepEqual(model.run(photo,w,h),expected)
 }
 // Other errors are not hidden, and the engine recovers.
 kernels.alloc=()=>{throw new TypeError('test')}
 assert.throws(()=>model.run(photo,w,h),/test/)
 delete kernels.alloc
 assert.deepEqual(model.run(photo,w,h),fast)

 // WebGPU keeps the pixels attached between frames of its own work. A
 // synchronous run in between ends that. Its views stay usable as arrays.
 kernels.begin(photo,w,h,true)
 const view=api.wideViewSteps(null,photo,w,h,64,false,plain.coverage).next().value
 assert.ok(view.p instanceof Uint8Array&&api.rasterOf(view.p))
 const box={x:20,y:20,w:60,h:150},before=api.patchDescriptor(view.p,view.w,view.h,box)
 model.run(photo,w,h)
 assert.equal(api.rasterOf(photo),null)
 assert.equal(api.rasterOf(view.p),null)
 near(api.patchDescriptor(view.p,view.w,view.h,box),before,3e-5,'detached view')

 // Without WebAssembly, or when only the larger module is refused.
 const load=(code,wasm)=>new (Function('module','WebAssembly',code+';return TinyVision')({},wasm))(bytes)
 const none=load(src,undefined)
 assert.equal(none.kernels,null)
 assert.deepEqual(none.run(photo,w,h,{fast:true}),load(old,undefined).run(photo,w,h,{fast:true}))
 class Module{constructor(b){if(b.length>4096)throw RangeError('too large');return new WebAssembly.Module(b)}}
 assert.deepEqual(load(src,{Module,Instance:WebAssembly.Instance}).run(photo,w,h),expected)
}

const sizes=[[1,1],[2,90],[12,13],[33,61],[129,241],[287,159],[90,400],[400,90],[512,288]]
const workers=6
async function part(index){
 const samples=await photos()
 const tasks=[...samples.map(([key,p,w,h])=>()=>compare(key,p,w,h)),()=>{lifetime(...samples[1].slice(1));return 0},
  ()=>{for(const [w,h] of sizes)compare(w+'x'+h,synthetic(w,h),w,h);return 0}]
 return tasks[index]()
}
if(isMainThread)Promise.all(Array.from({length:workers},(_,i)=>new Promise((done,fail)=>{
 new Worker(__filename,{workerData:i}).once('message',done).once('error',fail)
}))).then(counts=>{
 console.log('SIMD engine: '+counts.reduce((a,b)=>a+b)+' sample boxes match v25.2, plain JavaScript is identical.')
})
else part(workerData).then(n=>parentPort.postMessage(n))
