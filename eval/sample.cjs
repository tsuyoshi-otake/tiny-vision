'use strict'
// Local, deterministic media dispatch and queue test. No browser or network.
const assert=require('node:assert/strict')
const src=require('node:fs').readFileSync(process.argv[2]||'demo/app.js','utf8')
const loader=src.slice(src.indexOf('let sourceAbort='),src.indexOf('async function openMedia('))
const instantiate=Function('window','navigator','MediaSource','URL','fetch','error',
 'let url=null,gen=1;'+loader+';return loadSample')
const tick=()=>new Promise(resolve=>setImmediate(resolve))

async function simulate({hls=true,mse=true,brands,h264=true}={}){
 const v=new EventTarget(),requests=[],errors=[],segments=[]
 v.currentTime=0
 v.canPlayType=type=>(type.includes('mpegurl')?hls:h264)?'maybe':''
 let ms
 class Source extends EventTarget{
  static isTypeSupported(){return mse}
  constructor(){super();ms=this;this.sourceBuffers=[];this.readyState='open'}
  addSourceBuffer(){
   assert.equal(this.sourceBuffers.length,0)
   const buf=new EventTarget()
   this.sourceBuffers.push(buf)
   buf.buffered={get length(){return segments.length},start:i=>6*segments[i],end:i=>6*(1+segments[i])}
   buf.appendBuffer=path=>{
    assert(!buf.updating)
    assert.equal(buf.timestampOffset,-.08)
    this.readyState='open'
    if(path!=='init.mp4')segments.push(+path.slice(4,6))
    buf.updating=true
    queueMicrotask(()=>{buf.updating=false;buf.dispatchEvent(new Event('updateend'))})
   }
   return buf
  }
  endOfStream(){
   assert.equal(this.readyState,'open')
   assert(segments.includes(10))
   this.readyState='ended'
  }
 }
 const URL={createObjectURL:o=>o===ms?'blob:mse':'blob:full'}
 const nav=brands?{userAgentData:{brands:brands.map(brand=>({brand}))}}:{}
 const fetch=async path=>{
  const part=path.split('/').at(-1)
  requests.push(part)
  return {ok:true,arrayBuffer:async()=>part}
 }
 const load=instantiate({MediaSource:Source},nav,Source,URL,fetch,e=>errors.push(e))
 await load(v,1)
 if(ms)ms.dispatchEvent(new Event('sourceopen'))
 await tick()
 assert.deepEqual(errors,[])
 const seek=async t=>{
  v.currentTime=t
  v.dispatchEvent(new Event('seeking'))
  v.dispatchEvent(new Event('timeupdate'))
  await tick()
  assert.deepEqual(errors,[])
 }
 return {v,requests,seek,ms}
}

async function main(){
 const brands=['Chromium','Not A Brand']
 for(const opts of [{},{brands,mse:false},{brands:['Other Browser']}]){
  const {v,requests}=await simulate(opts)
  assert.equal(v.src,'samples/shibuya/index.m3u8')
  assert.deepEqual(requests,[])
 }
 for(const opts of [{brands},{hls:false}]){
  const {v,ms,requests,seek}=await simulate(opts)
  assert.equal(v.src,'blob:mse')
  assert.equal(ms.duration,66)
  assert.deepEqual(requests,['init.mp4','view00.m4s','view01.m4s','view02.m4s'])
  await seek(32.05)
  assert.deepEqual(requests.slice(4),['view05.m4s','view06.m4s','view07.m4s'])
  await seek(0)
  assert.equal(requests.length,7)
  await seek(64)
  assert.equal(requests.at(-1),'view10.m4s')
  assert.equal(ms.readyState,'ended')
  await seek(18)
  assert.equal(ms.readyState,'open')
  assert.deepEqual(requests.slice(-2),['view03.m4s','view04.m4s'])
  await seek(53)
  assert.equal(ms.readyState,'ended')
  assert.equal(requests.length,12)
  assert.equal(new Set(requests).size,12)
 }
 for(const h264 of [true,false]){
  const {v,requests}=await simulate({hls:false,mse:false,h264})
  assert.equal(v.src,'blob:full')
  assert.equal(requests.length,h264?12:5)
 }
 console.log('OK HLS / MSE / blob selection, seek, bounded fetch, loop and reopen')
}
main().catch(e=>{console.error(e);process.exitCode=1})
