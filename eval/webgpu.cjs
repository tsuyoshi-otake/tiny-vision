// Hardware-independent checks for the CPU path, batched GPU plan and worker
// recovery. Run bench/webgpu.py as well to exercise the four WGSL kernels.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const read=f=>fs.readFileSync(f,'utf8')
const before=require('../release/tiny-vision-5k-v25.js')
const Model=require('..'),bytes=fs.readFileSync('release/vision-5k-v25.bin')
const previous=new before(bytes),model=new Model(bytes),plain=new Model(bytes,{simd:false})
const src=read('release/tiny-vision-5k-v25.3.js')
const {videoPlan,videoLevels,sampleLevels,videoCoefficients}=Function('module',src+
 ';return {videoPlan,videoLevels,sampleLevels,videoCoefficients}')()
const kernels=videoCoefficients(model)
assert.equal(kernels.layers.length,10)
for(const [index,layer] of kernels.layers.entries()){
 const start=kernels.offsets[index]*4
 assert.deepEqual(kernels.data.slice(start,start+16),layer.bias)
 for(let k=0;k<3*layer.kw;k++){
  const row=start+16+k*256
  assert.deepEqual(kernels.data.slice(row,row+16*layer.c),layer.weights.slice(16*k*layer.c,16*(k+1)*layer.c))
  if(layer.c===15)assert.ok(kernels.data.slice(row+240,row+256).every(x=>x===0))
 }
}
function pixels(w,h){
 const p=new Uint8Array(w*h*4)
 for(let j=0;j<p.length;j++)p[j]=(j*31^(j>>7)*89)&255
 return p
}
for(const [w,h] of [[12,13],[129,241],[287,159],[512,288]]){
 const p=pixels(w,h)
 for(const crowds of [true,false]){
  const opts={fast:true,crowds,threshold:.7}
  assert.deepEqual(plain.run(p,w,h,opts),previous.run(p,w,h,opts))
  const levels=[...sampleLevels(videoLevels(model,w,h,crowds),{p,w,h},true)]
  if(!levels.length)continue
  const plan=videoPlan(levels,kernels,256)
  const {tiles,passes,grids,outputs,capacity}=plan
  assert.equal(passes.length,crowds?7:5)
  assert.equal(capacity,grids.reduce((s,g)=>s+g.U*g.V,0))
  assert.equal(outputs,grids.reduce((s,g)=>s+(g.U-8)*(g.V-14)*(g.extra?2:1),0))
  let written=0
  for(const {offset,size,src,dst} of passes){
   assert.notEqual(src,dst)
   assert.equal(offset%256,0)
   assert.equal(size%32,0)
   for(let k=offset/4;k<(offset+size)/4;k+=8){
    const [input,output,width,first,n,coeff,kw,d]=tiles.subarray(k,k+8)
    assert.ok(kernels.offsets.includes(coeff))
    assert.ok(first<n&&first%64===0)
    const end=n-1+((n/(width+1-kw))-1)*(kw-1)+2*d*width+kw
    assert.ok(input+end<=capacity)
    assert.ok(output+n<=(dst===2?outputs:capacity))
    if(dst===2)written+=Math.min(64,n-first)
   }
  }
  assert.equal(written,outputs)
 }
}
// The extra photo pyramid has A and B at every scale and an optional
// third branch at the finest scales. Its first two shared layers must
// remain intact until B consumes them.
for(const fine of [false,true]){
 const levels=[{g:{U:43,V:30},extra:fine},{g:{U:15,V:20},extra:false}]
 const {grids,passes,outputs}=videoPlan(levels,kernels,256,true)
 assert.equal(passes.length,fine?10:8)
 const ends=[]
 for(const g of grids){
  assert.equal(g.base!==undefined,g.extra)
  for(const start of [g.aux,g.side,...(g.extra?[g.base]:[])]){
   assert.ok(Number.isInteger(start))
   ends.push([start,start+(g.U-8)*(g.V-14)])
  }
 }
 let next=0
 for(const [start,end] of ends.sort((a,b)=>a[0]-b[0])){
  assert.equal(next,start)
  next=end
 }
 assert.equal(next,outputs)
 assert.ok(passes.slice(2).every(p=>p.dst!==0))
}
const p=pixels(147,120)
assert.deepEqual(plain.run(p,147,120),previous.run(p,147,120))

// Instantiate the actual blob worker source with an injected GPU failure.
const app=read('demo/app.js'),logic=app.slice(app.indexOf('  const logic='),app.indexOf('  const path=URL.createObjectURL'))
const worker=Function('model','frameDetector',logic+';return logic')(bytes,Function(read('demo/still.js')+';return frameDetector')())
async function check(){
 const create=Function('module','globalThis','navigator',src+';return VideoGPU')
 for(const adapter of [null,{info:{isFallbackAdapter:true}},{isFallbackAdapter:true}]){
  const navigator={gpu:{requestAdapter:async()=>adapter}}
  const GPU=create(undefined,{navigator},navigator)
  await assert.rejects(new GPU(model).run(p,147,120),/adapter unavailable|software WebGPU/)
 }
 const calls=[]
 class Failing{
  async run(data,w,h,opts){
   calls.push({data,w,h,opts})
   throw Error('device lost')
  }
 }
 const opts={fast:true,crowds:true,time:1,threshold:.7}
 const frame={data:p,width:147,height:120}
 const result=await new Promise(resolve=>{
  const self={postMessage:resolve}
  Function('TinyVision','VideoGPU','self','navigator',worker)(Model,Failing,self,{gpu:{}})
  self.onmessage({data:{frame,opts,gpu:true}})
 })
 assert.equal(calls.length,1)
 assert.strictEqual(calls[0].data,p)
 assert.equal(calls[0].opts.time,null)
 assert.equal(result.gpu,false)
 assert.equal(result.time,1)
 assert.deepEqual(result.boxes,model.run(p,147,120,{...opts,time:null}))
 // Photo and paused-frame inference uses the async GPU interface.
 // Changing only the displayed threshold should not repeat a scan.
 const scans=[]
 class Photo{
  async photo(data,w,h,settings){
   scans.push(settings)
   assert.equal(settings.time,null)
   return [{score:.85,x:3},{score:1.28,x:7}]
  }
 }
 const port={}
 Function('TinyVision','VideoGPU','self','navigator',worker)(Model,Photo,port,{gpu:{}})
 const send=(opts,revision=1)=>new Promise(resolve=>{
  port.postMessage=resolve
  port.onmessage({data:{frame,revision,floor:-.4,opts:{time:2,extended:true,threshold:.7,...opts},gpu:true}})
 })
 const first=await send({})
 assert.equal(first.gpu,true)
 assert.equal(first.reused,false)
 first.boxes[1].x=0
 const again=await send({threshold:1.2})
 assert.equal(again.reused,true)
 assert.deepEqual(again.boxes,[{score:1.28,x:7}])
 for(const mode of [{verify:'support'},{verify:false},{extended:false}])
  assert.equal((await send(mode)).reused,false)
 assert.equal((await send({})).reused,true)
 assert.equal((await send({},2)).reused,false)
 assert.equal(scans.length,5)
 assert.ok(scans.every(opt=>opt.threshold===-.4))
 console.log('Verified GPU photo branching, paused-frame caching and mode changes.')
 console.log('Verified CPU parity, GPU batch bounds, software adapter rejection and same-frame CPU retry.')
}
check().catch(e=>{console.error(e);process.exitCode=1})
