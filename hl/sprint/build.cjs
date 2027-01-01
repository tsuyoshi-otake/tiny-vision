// Incremental build from the pinned v26.3 experiment, leaving its files intact.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const read=name=>fs.readFileSync(path.join(__dirname,name),'utf8')
const save=(name,data)=>fs.writeFileSync(path.join(__dirname,name),data)
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex')
const base=read('../parity/tiny-vision-5k-v26.3.js')
assert.equal(sha(base),'4010a7edf4354b48d9a6ee93cdfacdcdd4c83394b6ca146bc303509e89324713')
const html=read('../parity/tiny-vision-5k-v26.3.html')
assert.equal(sha(html),'e35a227811e6143a36150f2a50e2262b22243b3a9d5f613e289296aa892d36c9')
let js=base
function change(old,now){
 assert.equal(js.split(old).length,2,old)
 js=js.replace(old,()=>now)
}
change('class Kernels{',`// Optional CPU accelerator. In a browser this branch is never entered.
function nativeConvolution(){
 if(typeof module==='undefined'||!module.exports||typeof require!=='function'||
    typeof process==='undefined'||process.platform!=='linux'||process.arch!=='x64'||
    process.env.TINY_VISION_WASM_ONLY==='1')return null
 try{
  const fn=require('./conv.node')
  if(typeof fn==='function')return fn
 }catch{}
 return null
}
class Kernels{`)
change('  this.code=code\n  this.epoch=0','  this.code=code\n  this.native=nativeConvolution()\n  this.epoch=0')
change('  const counts=code.scan(r.pixels,r.integral,r.w,r.h,U,V,s,ox,oy,...nets,work,this.records)',`  let counts
  if(this.native&&U<=16384&&V<=16384&&U*V<=16000000){
   code.describe_level(r.pixels,r.integral,r.w,r.h,U,V,s,ox,oy,work,work+16*(16*U*V+16))
   counts=this.native(code.memory.buffer,U,V,...nets,work,this.records)
  }else counts=code.scan(r.pixels,r.integral,r.w,r.h,U,V,s,ox,oy,...nets,work,this.records)`)
change(base.slice(base.indexOf('// Exactly one unfinished view'),base.indexOf('const DIM=115')),read('gates.js')+'\n')
const {feature,cut,left,right}=JSON.parse(read('results/search.json')).policy
assert.equal(feature,'horizontal')
assert(Number.isInteger(cut)&&cut>=0&&cut<=1020)
for(const order of [left,right])assert.deepEqual(order.slice().sort(),[1,2,3,4])
change('sum+=p[j]+2*p[j+1]+p[j+2]',
 'sum+=Math.abs(p[j]+2*p[j+1]+p[j+2]-p[j+4]-2*p[j+5]-p[j+6])')
change('return (sum>>>7)<=387?[1,2,4,3]:[1,4,2,3]',
 'return (sum>>>7)<='+cut+'?'+JSON.stringify(left)+':'+JSON.stringify(right))
// Only voteRank consumers use a prefix. Leave BodyDetector.raw, the
// standalone pyramid and video paths unchanged.
change('function runViews(net,steps){',read('prefix.js')+'\nfunction runViews(net,steps){')
change('steps.next(cpuView(net,item.value))','steps.next(rankedView(net,item.value))')
change('const raw=this.raw(p,w,h,minH,1.18,true,phase,f)',
 'const raw=rankedView(this,{p,w,h,minH,phase,f})')
// Reuse clusters only for the same activation array, thresholds and
// detector. A new array is created for every photo and backend attempt.
change('function scalePeaks(detector,p,w,h,raw,minW=5,minH=24,cap=15,local=0){',`const peaksByStream=new WeakMap()
function scalePeaks(detector,p,w,h,raw,minW=5,minH=24,cap=15,local=0){
 let cache=peaksByStream.get(raw)
 if(!cache||cache.detector!==detector||cache.p!==p||cache.w!==w||cache.h!==h){
  cache={detector,p,w,h,lists:new Map()}
  peaksByStream.set(raw,cache)
 }
 const key=[minW,minH,cap,local].join(',')
 if(cache.lists.has(key))return cache.lists.get(key)
 const result=computePeaks(detector,p,w,h,raw,minW,minH,cap,local)
 cache.lists.set(key,result)
 return result
}
function computePeaks(detector,p,w,h,raw,minW,minH,cap,local){`)
// One protected person is already sufficient to require the second
// height. Start the helper then, retaining both possible detail gates.
change('if(start&&(base.length<cfg[28]||!needsFine(model,base)))return true',
 'if(start&&!certain&&(base.length<cfg[28]||!needsFine(model,base)))return true')
change('if(!start)memo.pyramids.set(false,','memo.pyramids.set(false,')
change('Thus the zoom, detail and fine-network gates are already settled.',
 'Eligibility is still decided by the original coverage and fine gates.')
const pool=read('../parity/photo-pool.cjs').replace('5k-v26.3.js','5k-v26.4.js')
const page=html.replace(base,()=>js).replaceAll('5K v26.3 HL','5K v26.4 HL')
for(const [file,data] of [['tiny-vision-5k-v26.4.js',js],['photo-pool.cjs',pool],['tiny-vision-5k-v26.4.html',page]]){
 save(file,data)
 console.log(file,Buffer.byteLength(data),sha(data))
}
