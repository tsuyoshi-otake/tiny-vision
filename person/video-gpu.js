// WebGPU for photos, paused frames and live video. Group pyramid levels
// into bounded batches. A video frame uses one submission and readback.
// One invocation computes all 16 channels at one spatial position.
const videoKernel=`
struct Tile {
  src: u32, dst: u32, width: u32, first: u32,
  count: u32, coeff: u32, kw: u32, dilation: u32,
}
@group(0) @binding(0) var<storage,read> tiles: array<Tile>;
@group(0) @binding(1) var<storage,read> weights: array<vec4f>;
@group(0) @binding(2) var<storage,read> inputGrid: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> outputGrid: array<vec4f>;
fn silu(x: vec4f) -> vec4f { return x / (vec4f(1.0) + exp(-x)); }
@compute @workgroup_size(64)
fn convolve(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let cell = t.first + lane;
  if (cell >= t.count) { return; }
  let y = cell / (t.width + 1u - t.kw);
  let origin = t.src + cell + y * (t.kw - 1u);
  var i = t.coeff;
  var a = weights[i];
  var b = weights[i+1u];
  var c = weights[i+2u];
  var d = weights[i+3u];
  i += 4u;
  for (var row = 0u; row < 3u; row++) {
    let line = 4u * (origin + row * t.dilation * t.width);
    for (var k = 0u; k < 4u * t.kw; k++) {
      let v = inputGrid[line+k];
      a += v.x * weights[i];     b += v.x * weights[i+1u];
      c += v.x * weights[i+2u];  d += v.x * weights[i+3u];
      a += v.y * weights[i+4u];  b += v.y * weights[i+5u];
      c += v.y * weights[i+6u];  d += v.y * weights[i+7u];
      a += v.z * weights[i+8u];  b += v.z * weights[i+9u];
      c += v.z * weights[i+10u]; d += v.z * weights[i+11u];
      a += v.w * weights[i+12u]; b += v.w * weights[i+13u];
      c += v.w * weights[i+14u]; d += v.w * weights[i+15u];
      i += 16u;
    }
  }
  let dst = 4u * (t.dst + cell);
  outputGrid[dst] = silu(a);
  outputGrid[dst+1u] = silu(b);
  outputGrid[dst+2u] = silu(c);
  outputGrid[dst+3u] = silu(d);
}`

// Produce one angle/magnitude pair per subpixel, then gather up to 9 x 9
// contributions per cell in raster order. No floating-point atomics.
// The last six channels are sampled on the CPU with the original rounding.
const videoHog=`
struct Tile {
  src: u32, dst: u32, width: u32, first: u32,
  count: u32, height: u32, pad1: u32, pad2: u32,
}
@group(0) @binding(0) var<storage,read> tiles: array<Tile>;
@group(0) @binding(1) var<storage,read_write> grid: array<f32>;
@group(0) @binding(2) var<storage,read_write> grad: array<vec2f>;
@group(0) @binding(3) var<storage,read_write> hist: array<vec4f>;

@compute @workgroup_size(64)
fn gradient(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let k = t.first * 25u + group.y * 64u + lane;
  if (k >= t.count * 25u) { return; }
  let w = t.width * 5u;
  let x = k % w;
  let y = k / w;
  if (x < 2u || y < 2u || x + 3u >= w || y + 3u >= t.height * 5u) { return; }
  let i = t.src + k;
  let dx = grid[i+1u] - grid[i-1u];
  let dy = grid[i+w] - grid[i-w];
  let mag = length(vec2f(dx,dy));
  var v = vec2f(0.0);
  if (mag >= 1.0) {
    v = vec2f(mag, atan2(dy,dx) * 2.54647908947 + 8.0);
  }
  grad[t.dst * 25u + k] = v;
}

@compute @workgroup_size(64)
fn histogram(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let cell = t.first + lane;
  if (cell >= t.count) { return; }
  let x = cell % t.width * 5u + 2u;
  let y = cell / t.width * 5u + 2u;
  let w = t.width * 5u;
  var bins: array<f32,8>;
  let end = min(y + 5u,t.height * 5u - 3u);
  let right = min(x + 5u,w - 3u);
  for (var j = max(6u,y) - 4u; j < end; j++) {
    let wy = 1.0 - abs(f32(j)-f32(y)) * 0.2;
    for (var i = max(6u,x) - 4u; i < right; i++) {
      let v = grad[t.dst * 25u + j * w + i];
      let s = v.x * (1.0 - abs(f32(i)-f32(x)) * 0.2) * wy;
      let b = u32(v.y);
      let f = fract(v.y);
      bins[b & 7u] += s * (1.0-f);
      bins[(b+1u) & 7u] += s * f;
    }
  }
  let out = 3u * (t.dst + cell);
  let a = vec4f(bins[0],bins[1],bins[2],bins[3]);
  let b = vec4f(bins[4],bins[5],bins[6],bins[7]);
  hist[out] = a;
  hist[out+1u] = b;
  hist[out+2u] = vec4f(dot(a,a)+dot(b,b));
}

fn blockNorm(t: Tile, cell: u32) -> f32 {
  if ((cell+1u) % t.width == 0u || cell+t.width >= t.count) { return 0.0; }
  let i = (t.dst+cell) * 3u + 2u;
  let k = i + 3u*t.width;
  return inverseSqrt(2000.0 + hist[i].x + hist[i+3u].x + hist[k].x + hist[k+3u].x);
}

@compute @workgroup_size(64)
fn normalizeGrid(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let cell = t.first + lane;
  if (cell >= t.count) { return; }
  let i = (t.dst+cell)*3u;
  let k = (t.dst+cell)*16u;
  var mul = vec4f(0.0);
  if (cell > t.width && cell + t.width + 1u < t.count) {
    mul = vec4f(blockNorm(t,cell),blockNorm(t,cell-1u),
                blockNorm(t,cell-t.width),blockNorm(t,cell-t.width-1u));
  }
  for (var j = 0u; j < 8u; j++) {
    let bins = min(vec4f(0.25),hist[i+j/4u][j%4u]*mul);
    let m = floor(0.5+127.0*(bins.x+bins.y+bins.z+bins.w));
    grid[k+j] = (m-${shifts[0]}.0)/${divisors[0]}.0;
  }
  let magnitude = 34.0 * log(1.0 + sqrt(hist[i+2u].x) / 8.0);
  grid[k+8u] = (min(255.0,floor(0.5+magnitude))-${shifts[8]}.0)/${divisors[8]}.0;
}`

// Each layer starts with a bias vector. Pad the 15-channel HOG input to
// 16 channels so every layer can use the same aligned vector operations.
function videoCoefficients(model){
 const layers=model.person.net.conv.concat(model.grids[0].conv.slice(3),model.grids[1].conv.slice(2))
 const data=new Float32Array(layers.reduce((n,l)=>n+16+3*l.kw*256,0))
 let i=0
 const offsets=layers.map(({c,kw,weights,bias})=>{
  const index=i/4
  data.set(bias,i);i+=16
  for(let j=0;j<3*kw;j++){
   data.set(weights.subarray(j*c*16,(j+1)*c*16),i)
   i+=256
  }
  return index
 })
 return {data,offsets,layers}
}

// A holds the input and layer 2, B layers 1 and 3. Reuse the gradient
// buffer for layer 4 so the two shared layers survive all three branches.
// The primary and A branches also share layer 3. Only the extra photo
// scan needs branch B, and only its finest levels may use all three.
function videoPlan(levels,kernels,alignment,alternate=false){
 let capacity=0,outputs=0
 const grids=levels.map(({g:{U,V},extra})=>{
  const grid={offset:capacity,extra,U,V}
  capacity+=U*V
  return grid
 })
 const tiles=[],passes=[]
 for(const {offset,U,V} of grids){
  for(let start=0;start<U*V;start+=64)
   tiles.push(capacity*16+offset*25,offset,U,start,U*V,V,0,0)
 }
 const hogSize=tiles.length*4
 for(let i=0;i<(alternate?10:7);i++){
  const {kw,d}=kernels.layers[i],final=i===4||i===6||i===9
  const layer=i<5?i:i<7?i-2:i-5
  while((tiles.length*4)%alignment)tiles.push(0)
  const offset=tiles.length*4
  for(const g of grids){
   if(!g.extra&&(alternate?(i===3||i===4):i>=5))continue
   const width=g.U-2*layer,height=g.V-(layer===4?10:2*layer)
   const count=(width+1-kw)*(height-2*d)
   let dst=g.offset
   if(final){
    dst=outputs;outputs+=count
    if(i===4)g.base=dst
    else if(i===6)g.aux=dst
    else g.side=dst
   }
   for(let start=0;start<count;start+=64)
    tiles.push(g.offset,dst,width,start,count,kernels.offsets[i],kw,d)
  }
  const size=tiles.length*4-offset
  if(size)passes.push({offset,size,src:final?5:layer%2,dst:final?2:layer===3?5:1-layer%2})
 }
 return {capacity,outputs,grids,passes,hogSize,tiles:new Uint32Array(tiles)}
}

class VideoGPU{
 constructor(model,{allowSoftware=false}={}){
  this.allowSoftware=allowSoftware
  this.model=model
 }
 async initialize(){
  if(!globalThis.navigator?.gpu)throw Error('WebGPU unavailable')
  const adapter=await navigator.gpu.requestAdapter()
  if(!adapter)throw Error('WebGPU adapter unavailable')
  if(!this.allowSoftware&&(adapter.info?.isFallbackAdapter||adapter.isFallbackAdapter))
   throw Error('Only software WebGPU is available')
  const device=this.device=await adapter.requestDevice()
  device.lost.then(()=>{this.lost=true})
  device.addEventListener('uncapturederror',()=>{this.lost=true})
  const cnn=device.createShaderModule({code:videoKernel})
  const hog=device.createShaderModule({code:videoHog})
  const [pipeline,...preprocess]=await Promise.all(
   ['convolve','gradient','histogram','normalizeGrid'].map((entryPoint,i)=>
    device.createComputePipelineAsync({layout:'auto',compute:{module:i?hog:cnn,entryPoint}})))
  this.pipeline=pipeline
  this.preprocess=preprocess
  const kernels=this.kernels=videoCoefficients(this.model)
  this.weights=this.upload(kernels.data)
 }
 upload(data){
  const b=this.device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true})
  new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer,data.byteOffset,data.byteLength))
  b.unmap()
  return b
 }
 clear(){
  if(!this.buffers)return
  for(const b of this.buffers)b.destroy()
  this.buffers=null
 }
 destroy(){
  this.lost=true
  this.clear()
  this.device?.destroy()
 }
 prepare(levels,key,alternate){
  if(key!==null&&this.buffers&&this.key===key)return this.plan
  this.clear()
  const device=this.device,usage=GPUBufferUsage
  const plan=videoPlan(levels,this.kernels,device.limits.minStorageBufferOffsetAlignment,alternate)
  const {capacity,outputs,tiles,passes}=plan
  const buffer=(size,usage)=>device.createBuffer({size,usage})
  const inputs=capacity*64,bytes=outputs*64
  const a=buffer(inputs+capacity*25*4,usage.STORAGE|usage.COPY_DST)
  const b=buffer(inputs,usage.STORAGE)
  const out=buffer(bytes,usage.STORAGE|usage.COPY_SRC)
  const read=buffer(bytes,usage.MAP_READ|usage.COPY_DST)
  const tasks=this.upload(tiles)
  const grad=buffer(capacity*25*8,usage.STORAGE)
  const buffers=this.buffers=[a,b,out,read,tasks,grad]
  // Scratch B holds the histogram until the first convolution overwrites it.
  const binding=[{buffer:tasks,offset:0,size:plan.hogSize},{buffer:a},{buffer:grad},{buffer:b}]
  const preprocess=this.preprocess.map((pipeline,i)=>{
   const indices=[[0,1,2],[0,2,3],[0,1,3]][i]
   const entries=indices.map(k=>({binding:k,resource:binding[k]}))
   return {pipeline,group:device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries})}
  })
  for(const pass of passes){
   pass.group=device.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[
    {binding:0,resource:{buffer:tasks,offset:pass.offset,size:pass.size}},
    {binding:1,resource:{buffer:this.weights}},
    {binding:2,resource:{buffer:buffers[pass.src]}},
    {binding:3,resource:{buffer:buffers[pass.dst]}}
   ]})
  }
  this.key=key
  return this.plan={...plan,bytes,preprocess,input:new Float32Array(capacity*41)}
 }
 async evaluate(levels,key,alternate=false){
  const device=this.device
  const plan=this.prepare(levels,key,alternate)
  const {input,passes,grids,bytes}=plan
  for(let i=0;i<levels.length;i++){
   const {m,g}=levels[i].g
   input.set(g,plan.capacity*16+grids[i].offset*25)
   for(let j=0,k=grids[i].offset*16;j<m.length;j+=15,k+=16)
    for(let c=9;c<15;c++)input[k+c]=(m[j+c]-shifts[c])/divisors[c]
  }
  const [a,,out,read]=this.buffers
  device.queue.writeBuffer(a,0,input)
  const encoder=device.createCommandEncoder()
  const pass=encoder.beginComputePass()
  for(const [i,step] of plan.preprocess.entries()){
   pass.setPipeline(step.pipeline)
   pass.setBindGroup(0,step.group)
   pass.dispatchWorkgroups(plan.hogSize/32,i===0?25:1)
  }
  pass.setPipeline(this.pipeline)
  for(const task of passes){
   pass.setBindGroup(0,task.group)
   pass.dispatchWorkgroups(task.size/32)
  }
  pass.end()
  encoder.copyBufferToBuffer(out,0,read,0,bytes)
  device.queue.submit([encoder.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const result=[[],[],[]],{person,config,grids:nets}=this.model
  try{
   if(this.lost)throw Error('WebGPU device lost')
   const features=new Float32Array(read.getMappedRange())
   for(let i=0;i<grids.length;i++){
    const {U,V,base,aux,side}=grids[i],{s,ox,oy}=levels[i]
    function append(branch,net,start,limit){
     if(start===undefined)return
     const z=net.project(features,start*16,U-8,V-14)
     result[branch].push(...hypotheses(strongest(z),U,s,ox,oy,limit))
    }
    append(alternate?2:0,person.net,base,alternate?config[17]/100:undefined)
    append(alternate?0:1,nets[0],aux,config[17]/100)
    append(1,nets[1],side,config[15]/100)
   }
  }finally{read.unmap()}
  return result
 }
 // All photo views receive their original crop, origin and resolution.
 // Limit simultaneous allocations on mobile. A very large individual
 // level can occupy a batch by itself. Keep level order for tied scores.
 async scanPhoto(levels,alternate){
  const result=[[],[],[]]
  let batch=[],count=0
  const flush=async()=>{
   const streams=await this.evaluate(batch,null,alternate)
   for(let j=0;j<3;j++)result[j].push(...streams[j])
   batch=[];count=0
  }
  for(const item of levels){
   const {U,V}=item.g
   if(count&&count+U*V>65536)await flush()
   count+=U*V
   batch.push(item)
  }
  if(count)await flush()
  return alternate?result:result[0]
 }
 async photo(p,w,h,{threshold=.7,minHeight=64,extended=true,verify=true}={}){
  if(!(minHeight>=24))throw Error('Invalid minimum height')
  return this.process(p,w,h,async()=>{
   const steps=this.model.photoViews(p,w,h,threshold,minHeight,extended,verify,true)
   let next=steps.next()
   while(!next.done){
    const view=next.value
    const levels=view.alternate?photoLevels(this.model.config,w,h,view.useFine):viewLevels(view)
    const raw=await this.scanPhoto(sampleLevels(levels,view.alternate?{p,w,h}:view,true),!!view.alternate)
    next=steps.next(raw)
   }
   return next.value
  })
 }
 async run(p,w,h,{threshold=.7,crowds=true}={}){
  return this.process(p,w,h,async()=>{
   const levels=Array.from(sampleLevels(videoLevels(this.model,w,h,crowds),{p,w,h},true))
   if(!levels.length)return []
   const [raw,aux]=await this.evaluate(levels,w+'x'+h+':'+crowds)
   return videoBoxes(this.model,p,w,h,threshold,crowds,raw,aux)
  })
 }
 async process(p,w,h,compute){
  if(this.busy||this.lost)throw Error('WebGPU detector unavailable')
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w>1080||h>1080||p.length!==4*w*h)
   throw Error('Invalid frame size')
  this.busy=true
  try{
   if(!this.pipeline)await this.initialize()
   const device=this.device
   device.pushErrorScope('validation')
   device.pushErrorScope('out-of-memory')
   try{
    this.model.kernels?.begin(p,w,h,true)
    return await compute()
   }finally{
    this.model.kernels?.end()
    const errors=await Promise.all([device.popErrorScope(),device.popErrorScope()])
    if(errors.some(Boolean)||this.lost)throw Error('WebGPU computation failed')
   }
  }catch(error){
   this.destroy()
   throw error
  }finally{this.busy=false}
 }
}
