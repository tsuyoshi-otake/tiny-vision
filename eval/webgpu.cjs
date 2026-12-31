// Hardware-independent checks for the CPU path, batched GPU plan and worker
// recovery. Run bench/webgpu.py as well to exercise the four WGSL kernels.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const read=f=>fs.readFileSync(f,'utf8')
const before=require('../release/tiny-vision-5k-v25.js')
const Model=require('..'),bytes=fs.readFileSync('release/vision-5k-v25.bin')
const previous=new before(bytes),model=new Model(bytes)
const src=read('release/tiny-vision-5k-v25.1.js')
const {videoPlan,videoPyramid,videoCoefficients}=Function('module',src+
 ';return {videoPlan,videoPyramid,videoCoefficients}')()
const kernels=videoCoefficients(model)
assert.equal(kernels.layers.length,7)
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
  assert.deepEqual(model.run(p,w,h,opts),previous.run(p,w,h,opts))
  const levels=[]
  videoPyramid(model,p,w,h,crowds,(g,s,oy,extra)=>levels.push({g,s,oy,extra}),true)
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
const p=pixels(147,120)
assert.deepEqual(model.run(p,147,120),previous.run(p,147,120))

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
 assert.deepEqual(result.boxes,previous.run(p,147,120,{...opts,time:null}))
 console.log('Verified CPU parity, GPU batch bounds, software adapter rejection and same-frame CPU retry.')
}
check().catch(e=>{console.error(e);process.exitCode=1})
