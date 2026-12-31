'use strict'
// Replay motion and luma only. Decode video and detect people outside the timed loop.
// Run with taskset -c 1 node --v8-pool-size=1 bench/flow24.cjs [repo] [candidate].
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {spawn}=require('node:child_process')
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
const Y=1920*1080,RGBA=512*288*4
const raw=new Uint8Array(Y*60),rgba=new Uint8Array(RGBA*15)
const frames=Array.from({length:60},(_,i)=>raw.subarray(i*Y,(i+1)*Y))
const meta={visibleRect:{width:1920,height:1080},colorSpace:{fullRange:false}},layout={offset:0,stride:1920}
async function decode(clip,output,filter){
 const job=spawn('ffmpeg',['-nostdin','-v','error','-threads','1','-filter_threads','1','-i','pipe:0',
  '-vf','select=lt(n\\,60)'+filter,'-fps_mode','passthrough','-c:v','rawvideo','-threads','1','-f','rawvideo','pipe:1'],
  {stdio:['pipe','pipe','inherit']})
 job.stdin.write(read('samples/shibuya/init.mp4'))
 job.stdin.end(read('samples/shibuya/view'+clip+'.m4s'))
 let pos=0
 for await(const part of job.stdout){output.set(part,pos);pos+=part.length}
 assert.equal(pos,output.length)
}
function replay(kind,trace,check=false){
 const view=new views[kind](),sample=luma[kind]
 const timing=[],shown=[],gray=[]
 let step=0
 const cpu=process.cpuUsage()
 for(let j=0;j<144;j++){
  const t=j/60,start=performance.now()
  let sampled=false
  while(step<60&&step/25<=t){
   sampled=true
   const g=sample(frames[step],layout,meta,256,144)
   if(check)gray.push(g)
   assert(!view.motion.pushGray(g,256,144,step/25))
   if(step>=4&&!(step%4))view.observe(trace[step/4-1],(step-4)/25,.5,.5,t)
   step++
  }
  const r=view.frame(t)
  if(check)shown.push(r)
  if(sampled)timing.push(performance.now()-start)
 }
 const tm=process.cpuUsage(cpu)
 return check?{shown,gray}:{ms:(tm.user+tm.system)/1000,timing}
}
const ids=['00','04','06','09']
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
