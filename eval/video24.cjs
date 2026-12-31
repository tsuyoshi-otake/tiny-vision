// The previous standalone file is the reference for both main-thread steps.
// Usage: node eval/video24.cjs [project root] [directory containing demo/]
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const root=path.resolve(process.argv[2]||__dirname+'/..'),candidate=path.resolve(process.argv[3]||root)
const read=file=>fs.readFileSync(file,'utf8')
const old=read(root+'/release/tiny-vision-5k-v24.html')
const at=old.indexOf('class FrameMotion {'),end=old.indexOf('\n}',at)
assert(at>0&&end>at)
const Previous=Function(old.slice(at,end+2)+';return FrameMotion')()
const Current=require(candidate+'/demo/motion.js')
function sampler(src){
 const a=src.indexOf('function sampleLuma('),b=src.indexOf('async function sampleNative(',a)
 assert(a>=0&&b>a)
 return Function(src.slice(a,b)+';return sampleLuma')()
}
const before=sampler(old),after=sampler(read(candidate+'/demo/app.js'))
let seed=2425,pixels=0,steps=0
function random(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>24}
for(const [W,H,w,h]of [[1,1,1,1],[2,3,9,11],[97,77,97,77],[413,257,256,159],
 [640,360,256,144],[1920,1080,256,144],[720,1280,144,256],[1281,723,256,144]]){
 const stride=W+13,offset=7,bytes=Uint8Array.from({length:stride*H+offset},random)
 for(const fullRange of [false,true]){
  const args=[bytes,{offset,stride},{visibleRect:{width:W,height:H},colorSpace:{fullRange}},w,h]
  assert.deepEqual(after(...args),before(...args))
  pixels+=w*h
 }
}
// Exercise every byte pair at interpolation positions 0.25 and 0.75.
const samples=new Uint8Array(2*65536)
for(let i=0;i<65536;i++){samples[2*i]=i>>8;samples[2*i+1]=i}
for(const fullRange of [false,true]){
 const args=[samples,{offset:0,stride:2},{visibleRect:{width:2,height:65536},colorSpace:{fullRange}},4,65536]
 assert.deepEqual(after(...args),before(...args))
 pixels+=4*65536
}
// Clipped windows, textureless areas, ties, identity, integer translations and noise.
const W=54,H=48,oldFlow=new Previous(),newFlow=new Current()
for(const t of [oldFlow,newFlow]){t.w=W;t.h=H}
for(let mode=0;mode<6;mode++){
 const a=Uint8Array.from({length:W*H},(_,i)=>mode===0?45:mode===1?(i%2)*255:random())
 for(let dx=-4;dx<=4;dx++)for(let dy=-4;dy<=4;dy++){
  const b=Uint8Array.from(a,(v,i)=>mode===2?v:mode===3?random():mode===4?Math.min(255,v+random()%4):a[i-dy*W-dx]||0)
  for(const [x,y,w,h] of [[7,6,19,31],[-6,2,18,26],[43,22,15,30],[14,17,5,9]]){
   const args=[a,b,x,y,w,h]
   assert.deepEqual(newFlow.step(...args),oldFlow.step(...args))
   steps++
  }
 }
}
console.log('OK v24 playback parity:',pixels,'luma bytes and',steps,'motion estimates')
