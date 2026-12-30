// Node-only regression for the fast playback sampler. No browser or sample files required.
const fs=require('node:fs'),assert=require('node:assert/strict')
const Motion=require('../demo/motion.js')
const code=fs.readFileSync('demo/app.js','utf8')
const sampler=code.slice(code.indexOf('function sampleLuma('),code.indexOf('function sampleVideo('))
const gray=Function(sampler+';return sampleLuma')()
const src=(w,h,fullRange=true)=>({visibleRect:{width:w,height:h},colorSpace:{fullRange}})
const layout={offset:2,stride:4}
const gray2=Uint8Array.of(0,0,10,20,0,0,30,40)
assert.deepEqual([...gray(gray2,layout,src(2,2),1,1)],[25])
assert.deepEqual([...gray(gray2,layout,src(2,2),2,2)],[10,20,30,40])
const limited=Uint8Array.of(0,0,0,16,0,0,235,255)
assert.deepEqual([...gray(limited,layout,src(2,2,false),2,2)],[0,0,255,255])
// Reuse the same readback buffer with extra columns and rows. Each push
// owns its previous map. Head, shoulders and torso must move together.
const W=96,H=64,stride=W*2+10,Y=new Uint8Array(stride*(H*2+2)),g=new Motion(),rgb=new Motion()
const box={x:20,y:14,w:20,h:36}
for(let t=0;t<4;t++){
 const p=new Uint8ClampedArray(W*H*4)
 for(let i=0;i<H;i++)for(let j=0;j<W;j++){
  const x=j-2*t,y=i+t,v=(x*21+y*41+x*y*13)&255
  const k=2+2*i*stride+j*2
  Y[k]=Y[k+1]=Y[k+stride]=Y[k+stride+1]=v
  p.fill(v,(i*W+j)*4,(i*W+j)*4+3)
 }
 const luma=gray(Y,{offset:2,stride},src(W*2,H*2),W,H)
 assert.equal(g.pushGray(luma,W,H,t/25),rgb.push(p,W,H,t/25))
 assert.deepEqual(g.offset(box,0),rgb.offset(box,0))
 assert.deepEqual(g.offset(box,0),[2*t,-t||0])
}
assert.equal(g.pushGray(new Uint8Array(W*H).fill(255),W,H,.2),true)
assert.equal(g.pushGray(new Uint8Array(W),W,H,.24),true)
assert.equal(g.frames.length,0)
console.log('OK YUV stride, range, bilinear sample, motion, scene cut')
const cancel=code.slice(code.indexOf('function cancelInference('),code.indexOf('function finish('))
const setup=Function('VideoFrame','calls',`
 let video={currentTime:1},reading=null,plane=null,playing=true,workerFailed=false,planar=true,clock=null
 let debounce,worker,localDetect,busy,epoch=0
 const $=()=>({checked:true}),mini={width:512,height:288}
 const overlay={motion:{pushGray(g,w,h,t){calls.push(['motion',g[0],t]);return false}}}
 function infer(frame,t){calls.push(['detect',frame.width,frame.height,t])}
 ${cancel}
 ${sampler}
 return {sampleNative,cancelInference,enabled:()=>planar}
`)
async function delayed(){
 let closed=0
 const pending=[],calls=[]
 class Frame{
  constructor(){Object.assign(this,src(2,2),{format:'I420'})}
  allocationSize(){return 6}
  copyTo(bytes){
   return new Promise(resolve=>pending.push(value=>{bytes.fill(value);resolve([{offset:0,stride:2}])}))
  }
  close(){closed++}
 }
 const job=setup(Frame,calls)
 const a=job.sampleNative(1,true,1,1)
 job.cancelInference()
 const b=job.sampleNative(2,true,1,1)
 pending[1](80);pending[0](0)
 await Promise.all([a,b])
 assert.deepEqual(calls,[['motion',80,2],['detect',512,288,2]])
 assert.equal(closed,2)
 await setup(class extends Frame{constructor(){super();this.rotation=90}},calls).sampleNative(4,true,1,1)
 assert.equal(closed,3)
 assert.equal(calls.length,2)
 const unsupported=setup(class extends Frame{copyTo(){throw Error('unavailable')}},calls)
 await unsupported.sampleNative(5,true,1,1)
 assert(!unsupported.enabled())
 assert.equal(closed,4)
 assert.equal(calls.length,2)
 console.log('OK seek during asynchronous read, fresh pixel ownership, source close, unsupported frame fallback')
}
delayed().catch(e=>{console.error(e);process.exitCode=1})
