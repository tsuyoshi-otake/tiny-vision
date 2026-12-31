// Inspect the frozen B branch BEFORE its top-60 projection, without another
// convolution. Synchronous callbacks must not retain borrowed activation arrays.
'use strict'
const assert=require('node:assert/strict')
const {createHash}=require('node:crypto')
const fs=require('node:fs')
const path=require('node:path')
const bundle=path.resolve(__dirname,'../../release/tiny-vision-5k-v25.3.js')
const digest=b=>createHash('sha256').update(b).digest('hex')
assert.equal(digest(fs.readFileSync(bundle)),'5d6eee81133ac85faaba80d8bc9d3e3f84a5662f1216276ce13a3953f75775af',
 'The activation layout is version-specific. Use the original v25.3 release.')
// Reuse the exact v25.3 helpers, as in eval/proposals24.cjs. Never
// interpret model bytes as code. Only the digest-checked bundle is loaded.
const api=Function('module',fs.readFileSync(bundle,'utf8')+`
// Keep raw scans for the two passes over the same raster. Cache lifetime is
// exactly one synchronous call. Different scale schedules use separate keys.
 const originalPyramid = scanPyramid, originalView = cpuView, originalWarp = resample
    let active = null
    resample = (p,W,H,name,args,draw) => {
      const out = originalWarp(p,W,H,name,args,draw)
      if (active && p === active.image) active.warps.set(out, [name,args,W,H])
      return out
    }
    function memo(key, compute) {
      if (!active.cache.has(key)) active.cache.set(key, compute())
      else active.hits++
      return active.cache.get(key)
    }
    scanPyramid = (grids,p,w,h,cfg,fine) => {
      const run = () => originalPyramid(grids,p,w,h,cfg,fine)
      if (!active || p !== active.image) return run()
      return memo('pyramid-' + (fine ? 3 : 2), run)
    }
    cpuView = (net,v) => {
      const run = () => originalView(net,v)
      if (!active) return run()
      const warp = v.p === active.image ? 'input' : active.warps.get(v.p)
      if (!warp) return run()
      const key = JSON.stringify([warp,v.w,v.h,v.minH,v.phase,v.scales,v.rows,v.step])
      return memo(key,run)
    }
    function reuse(image,fn){
      if(active)throw Error('Reentrant photo comparison')
      active={image,cache:new Map(),warps:new WeakMap(),hits:0}
      try{return fn()}finally{active=null}
    }
    return {TinyVision,reuse,iou,scalePeaks,headLikelihood,peakVector,scaleScore,hypotheses,strongest,clipPerson}`)()
const Model=api.TinyVision
const original=fs.readFileSync(path.resolve(__dirname,'../../release/vision-5k-v25.bin'))
function instrument(bytes=original,options={}){
 const model=new Model(bytes,options),B=model.grids[1],engine=model.kernels
 let visit=null,current=null,simdVisited=false
 // person/kernels/lib.rs::scan finishes B last in buffer b. Kernels.scan
 // restores its arena mark on return. Read before the next allocation.
 if(engine){
  const scan=engine.scan
  engine.scan=function(r,level,networks){
   const work=Math.ceil(this.top/64)*64
   const out=scan.call(this,r,level,networks)
   if(visit&&networks[1]===B){
    const [u,v]=level.size,w=u-8,h=v-14
    const a=this.floats(work+4*(16*u*v+16),16*w*h)
    const k=out[1][5]
    assert(Math.fround((a[k*16]+a[k*16+8])*.5)===out[1][6],'Unexpected SIMD layout')
    simdVisited=true
    visit(a,w,h,level.s,out[1])
   }
   return out
  }
 }
 // Plain JS fallback, including when WebAssembly memory is exhausted.
 const pair=model.grids[0].pair,project=B.project
 model.grids[0].pair=function(grid,...args){
  current=grid
  try{return pair.call(this,grid,...args)}finally{current=null}
 }
 B.project=function(a,src,w,h){
  const z=project.call(this,a,src,w,h)
  // The release may retry a whole photo in JS after a partial SIMD run.
  // A partially visited grid would double-count early scales.
  if(visit&&current&&simdVisited)throw Error('Partial SIMD scan. Retry with simd:false')
  if(visit&&current)visit(a.subarray(src,src+16*w*h),w,h,current.s,api.strongest(z))
  return z
 }
 return {model,run(p,w,h,settings,fn){
  if(visit)throw Error('Reentrant trace')
  simdVisited=false
  visit=fn
  try{return model.run(p,w,h,settings)}finally{visit=null}
 }}
}
module.exports={instrument,Model,original,digest,api}
