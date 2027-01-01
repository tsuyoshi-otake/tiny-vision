// The SIMD engine for the CPU. Pixels are copied into WebAssembly memory at
// the start of a detection. Functions that read pixels look up the copy and
// use a kernel, or run their plain JavaScript when there is none. The plain
// version defines the result. Kernels agree with it up to Float32 rounding.
class KernelMemoryError extends Error{}
const rasters=new WeakMap()
class Raster{
 constructor(kernels,start,pixels,w,h){
  Object.assign(this,{kernels,epoch:kernels.epoch,start,pixels,w,h,summed:false})
  this.integral=kernels.alloc(4*(w+1)*(h+1)+16)
 }
}
function rasterOf(p){
 const r=p instanceof Raster?p:rasters.get(p)
 return r&&r.epoch===r.kernels.epoch?r:null
}
// Summed luminance for grids sampled in JavaScript. SIMD scans keep their own.
function luminance(p,w,h){
 const r=rasterOf(p)
 return r&&!r.kernels.mirror?null:integral(p,w,h)
}
// Resample in WebAssembly when the source is attached, else with draw().
function resample(p,W,H,name,args,draw){
 const r=rasterOf(p)
 if(r)return r.kernels.resample(r,W,H,name,args)
 const a=new Uint8Array(4*W*H)
 draw(a)
 return a
}
// Views are created and dropped in stack order.
function dropView(p){
 const r=rasterOf(p)
 if(r)r.kernels.top=r.start
}

const TOP=60,RECORD=18
class Kernels{
 static open(networks){
  try{
   const module=new WebAssembly.Module(Uint8Array.from(atob(kernelCode),x=>x.charCodeAt(0)))
   return new Kernels(new WebAssembly.Instance(module).exports,networks)
  }catch(e){return null} // No WebAssembly SIMD
 }
 constructor(code,networks){
  this.code=code
  this.epoch=0
  this.top=code.__heap_base.value
  this.records=this.alloc(4*3*TOP*RECORD)
  this.features=this.alloc(4*(560+224))
  this.networks=new Map(networks.map(net=>[net,this.network(net)]))
  this.base=this.top
 }
 alloc(bytes){
  const start=Math.ceil(this.top/64)*64,memory=this.code.memory
  const missing=start+bytes-memory.buffer.byteLength
  if(missing>0)try{memory.grow(Math.ceil(missing/65536))}
  catch(e){throw new KernelMemoryError('Not enough memory for the SIMD engine')}
  this.top=start+bytes
  return start
 }
 // Growing the memory detaches old views, so never keep the result.
 floats(ptr,n){return new Float32Array(this.code.memory.buffer,ptr,n)}
 bytes(ptr,n){return new Uint8Array(this.code.memory.buffer,ptr,n)}
 network({conv,head,bias}){
  const {code}=this,net=this.alloc(4*code.network_size()),mark=this.top
  const weights=this.alloc(4*Math.max(...conv.map(l=>l.weights.length)))
  for(const [i,l] of conv.entries()){
   this.floats(weights,l.weights.length).set(l.weights)
   code.prepare_layer(net,i,l.c,weights)
  }
  const tail=this.floats(net+4*code.network_bias(),165)
  for(const [i,l] of conv.entries())tail.set(l.bias,16*i)
  tail.set(head,80)
  tail.set(bias,160)
  this.top=mark
  return net
 }
 // mirror keeps a JavaScript copy of every resampled view for WebGPU.
 // Fractional pixels have no copy and always use plain JavaScript.
 begin(p,w,h,mirror=false){
  this.end()
  this.mirror=mirror
  if(!(p instanceof Uint8Array||p instanceof Uint8ClampedArray))return
  const start=this.top,pixels=this.alloc(4*w*h)
  this.bytes(pixels,4*w*h).set(p)
  rasters.set(p,new Raster(this,start,pixels,w,h))
 }
 // Forget all pixels, so a changed or reused array cannot match an old copy.
 end(){
  this.epoch++
  this.top=this.base
 }
 // A transformed photo crosses worker boundaries. Return an independent
 // byte array and leave no raster or live view into growable WASM memory.
 mixPixels(p,w,h,W,H,dx,dy,flip){
  if(!(p instanceof Uint8Array||p instanceof Uint8ClampedArray))return null
  const mark=this.top
  try{
   const src=this.alloc(p.byteLength),out=this.alloc(4*W*H)
   this.bytes(src,p.byteLength).set(p)
   this.code.warp_mix(src,w,h,out,W,H,dx,dy,+flip)
   return this.bytes(out,4*W*H).slice()
  }catch(e){
   if(!(e instanceof KernelMemoryError))throw e
   return null
  }finally{this.top=mark}
 }
 resample(source,W,H,name,args){
  const start=this.top,pixels=this.alloc(4*W*H)
  this.code[name](source.pixels,source.w,source.h,pixels,W,H,...args)
  const r=new Raster(this,start,pixels,W,H)
  if(!this.mirror)return r
  const a=this.bytes(pixels,4*W*H).slice()
  rasters.set(a,r)
  return a
 }
 // Strongest cells of one level for each network, in the format of strongest().
 scan(r,{s,ox,oy,size:[U,V]},networks,observe){
  const {code}=this,mark=this.top
  if(!r.summed)code.integral(r.pixels,r.w,r.h,r.integral)
  r.summed=true
  const work=this.alloc(4*code.scan_size(r.w,U,V))
  const nets=networks.map(net=>net?this.networks.get(net):0)
  const counts=code.scan(r.pixels,r.integral,r.w,r.h,U,V,s,ox,oy,...nets,work,this.records)
  // B runs last and its fifth layer is still in the second scratch plane.
  // Consume it before freeing work. Never retain views of WASM memory.
  if(observe){
   const W=U-8,H=V-14
   observe(this.floats(work+4*(16*U*V+16),16*W*H),W,H,s)
  }
  this.top=mark
  return nets.map((net,i)=>net?this.floats(this.records+4*i*TOP*RECORD,(counts>>8*i&255)*RECORD).slice():null)
 }
 patch(r,b,vector){
  this.code.patch(r.pixels,r.w,r.h,b.x,b.y,b.w,b.h,this.features,this.features+4*560)
  return (vector?this.floats(this.features+4*560,224):this.floats(this.features,560)).slice()
 }
 appearance(r,b){
  this.code.appearance(r.pixels,r.w,r.h,b.cx,b.y,b.w,b.h,this.features)
  return this.floats(this.features,24)
 }
}
