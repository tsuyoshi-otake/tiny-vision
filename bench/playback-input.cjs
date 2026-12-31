'use strict'
// Shared replay of four Shibuya clips. Decode 60 frames and use every
// fourth frame for detection. Display at 60 Hz with one detection of delay.
const {spawn}=require('node:child_process')
const assert=require('node:assert/strict')
module.exports=function playbackInput(read,views,luma){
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
 return {decode,raw,rgba,RGBA,replay,ids}
}
