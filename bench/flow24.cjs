'use strict'
// Replay motion and luma only. Decode video and detect people outside the timed loop.
// Run with taskset -c 1 node --v8-pool-size=1 bench/flow24.cjs [repo] [candidate].
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const root=path.resolve(process.argv[2]||__dirname+'/..'),candidate=path.resolve(process.argv[3]||root)
const read=p=>fs.readFileSync(path.join(root,p))
const old=read('release/tiny-vision-5k-v24.html').toString()
const at=old.indexOf('class FrameMotion {')
assert(at>0)
const Previous=Function(old.slice(at,old.indexOf('\n}',at)+2)+';return FrameMotion')()
const Current=require(candidate+'/demo/motion.js')
const overlay=read('demo/playback.js').toString()
const views=[Previous,Current].map(m=>Function('FrameMotion',overlay+';return PlaybackOverlay')(m))
const luma=[old,fs.readFileSync(candidate+'/demo/app.js','utf8')].map(s=>{
 const i=s.indexOf('function sampleLuma(')
 assert(i>0)
 return Function(s.slice(i,s.indexOf('async function sampleNative(',i))+';return sampleLuma')()
})
const TinyVision=require(root+'/release/tiny-vision-5k-v24.js')
const net=new TinyVision(read('release/vision-5k-v24.bin'))
const {decode,raw,rgba,RGBA,replay,ids}=require('./playback-input.cjs')(read,views,luma)
async function main(){
 const runs=[]
 for(const clip of ids){
  await decode(clip,raw,',extractplanes=y')
  await decode(clip,rgba,'*not(mod(n\\,4)),scale=512:288:flags=bilinear,format=rgba')
  net.reset()
  const trace=Array.from({length:15},(_,i)=>net.run(rgba.subarray(i*RGBA,(i+1)*RGBA),512,288,
   {fast:true,time:i*4/25,extended:false,threshold:.7}))
  assert.deepEqual(replay(1,trace,true),replay(0,trace,true))
  for(let i=-2;i<12;i++){
   const row=[]
   for(const mode of (i%2?[1,0]:[0,1]))row[mode]=replay(mode,trace)
   if(i>=0)runs.push(row)
  }
 }
 return runs
}
const sum=q=>q.reduce((a,b)=>a+b,0)
const sort=v=>v.slice().sort((a,b)=>a-b)
const med=v=>{const a=sort(v);return .5*(a[(a.length-1)>>1]+a[a.length>>1])}
const pct=(v,r)=>sort(v)[Math.ceil(v.length*r)-1]
function report(rows){
 const before=rows.map(x=>x[0].ms),after=rows.map(x=>x[1].ms)
 const ratios=after.map((v,k)=>v/before[k])
 const tick=i=>rows.flatMap(r=>r[i].timing)
 function metrics(a,b){
  const v=tick(a)
  return {total_cpu_ms:sum(b),per_update_cpu_ms:sum(b)/v.length,median_run_cpu_ms:med(b),max_run_cpu_ms:Math.max(...b),p50_ms:med(v),p95_ms:pct(v,.95),p99_ms:pct(v,.99),max_ms:Math.max(...v)}
 }
 return {n:rows.length,ticks:tick(0).length,wins:ratios.filter(x=>x<1).length,median_gain_pct:100*(1-med(ratios)),total_gain_pct:100*(1-sum(after)/sum(before)),worst_pair_pct:100*(1-Math.max(...ratios)),before:metrics(0,before),after:metrics(1,after)}
}
main().then(rows=>{
 const all=report(rows),clips=Object.fromEntries(ids.map((id,i)=>[id,report(rows.slice(i*12,i*12+12))]))
 console.log(JSON.stringify({node:process.version,all,clips,rows},(k,v)=>typeof v==='number'?+v.toFixed(5):v))
}).catch(e=>{console.error(e);process.exitCode=1})
