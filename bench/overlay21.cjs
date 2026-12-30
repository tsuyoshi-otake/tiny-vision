'use strict'
const fs=require('node:fs'), assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),{spawn}=require('node:child_process')
// Replay the frozen v21 fast path with both UIs. No browser timing or new training.
const path=require('node:path'),root=path.resolve(process.argv[2]||__dirname+'/..')
const read=p=>fs.readFileSync(path.join(root,p))
const corpus=JSON.parse(read('corpus/shibuya.json'))
const items=corpus.items.filter(i=>i.frame!=null)
assert.equal(corpus.fps,25)
assert.equal(items.length,21)
const Motion=require(root+'/demo/motion.js')
const Tracker=Function(read('track/track.js')+';return Tracker')()
const html=read('release/tiny-vision-5k-v21.html').toString()
const start=html.indexOf('class PlaybackOverlay {')
assert.ok(start>0)
const before=html.slice(start,html.indexOf('\n}\n',start)+2)
const after=fs.readFileSync(process.argv[3]||root+'/demo/playback.js','utf8')
const Classes=[before,after].map(s=>Function('FrameMotion',s+';return PlaybackOverlay')(Motion))
const W=640,H=360
let source,boxes
const grays=new Map()
const dims=b=>({...b,x:b.x*W/source,y:b.y*W/source,w:b.w*W/source,h:b.h*W/source})
const video=Buffer.concat(['init.mp4',...Array.from({length:11},(_,i)=>'view'+String(i).padStart(2,'0')+'.m4s')].map(x=>read('samples/shibuya/'+x)))
assert.equal(createHash('sha256').update(video).digest('hex'),corpus.video_sha256)
const clips=corpus.items.filter(i=>i.frame!=null).map(({frame})=>[Math.max(frame>=800?800:0,frame-30),frame])
const indices=[...new Set(clips.flatMap(([f,n])=>Array.from({length:n-f+1},(_,i)=>f+i)))]
const select=clips.map(([a,b])=>'between(n\\,'+a+'\\,'+b+')').join('+')
const TinyVision=require(root+'/release/tiny-vision-5k-v21.js')
const net=new TinyVision(read('release/vision-5k-v21.bin'))
async function extract(type,W,H){
 const mode=type==='gray'?'gray':'rgba', bytes=W*H*(type==='gray'?1:4)
 const p=spawn('ffmpeg',['-nostdin','-v','error','-threads','1','-filter_threads','1','-i','pipe:0','-vf','select='+select+',scale='+W+':'+H+':flags=bilinear,format='+mode,'-fps_mode','passthrough','-f','rawvideo','-threads','1','pipe:1'],{stdio:['pipe','pipe','inherit']})
 p.stdin.end(video)
 const raw=Buffer.alloc(bytes),out={}
 let offset=0,i=0
 for await (const chunk of p.stdout){
  let pos=0
  while(pos<chunk.length){
   const len=Math.min(raw.length-offset,chunk.length-pos)
   chunk.copy(raw,offset,pos,pos+len);offset+=len;pos+=len
   if(offset===raw.length){
    const f=indices[i++]
    if(type==='gray')grays.set(f,Buffer.from(raw))
    else out[f]=net.run(raw,W,H,{fast:true,extended:false,time:null,threshold:.7})
    offset=0
   }
  }
 }
 assert.equal(i,indices.length)
 assert.equal(offset,0)
 return out
}
function intersection(a,b){
 return Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*
        Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
}
function match(item,boxes){
 const [w,h]=item.size
 const scale=([x,y,r,b])=>({x:x*W/w,y:y*H/h,w:(r-x)*W/w,h:(b-y)*H/h})
 const gt=item.boxes.map(scale),ignore=item.ignore.map(scale),seen=new Set()
 let fp=0,ignored=0,tp=0,totalIoU=0,estHit=0,estMiss=0
 const solid=boxes.filter(b=>b.estimateAlpha==null).sort((a,b)=>b.score-a.score)
 const dashed=boxes.filter(b=>b.estimateAlpha!=null).sort((a,b)=>b.score-a.score)
 for(const b of solid.concat(dashed)){
  let k=-1,best=0
  gt.forEach((g,i)=>{
   const z=intersection(b,g),u=z/(b.w*b.h+g.w*g.h-z)
   if(!seen.has(i)&&u>best){k=i;best=u}
  })
  if(b.estimateAlpha==null)totalIoU+=best
  if(best>=.50){
   seen.add(k)
   if(b.estimateAlpha==null)tp++
   else estHit++
  }else if(ignore.some(g=>intersection(b,g)>=.5*b.w*b.h))ignored++
  else if(b.estimateAlpha==null)fp++
  else estMiss++
 }
 return {tp,fp,estHit,estMiss,ignored,count:solid.length,totalIoU,people:gt.length}
}
const quant=(a,q=.95)=>a[Math.floor(a.length*q)]
function sum(rows){
 const out={}
 for(const row of rows)for(const [k,v]of Object.entries(row))out[k]=(out[k]||0)+v
 out.F1=200*out.tp/(out.people+out.tp+out.fp)
 out.iou=out.totalIoU/out.count
 return out
}
function stats(a){
 const out=sum(a.rows)
 const q=a.changes.sort((a,b)=>a-b),v=a.speeds.sort((a,b)=>a-b),size=a.size.sort((a,b)=>a-b)
 const qbar=a=>a.reduce((t,v)=>t+v,0)/a.length
 return Object.assign(out,{pairs:v.length,triples:q.length,move95:quant(v),move99:quant(v,.99),move4:v.filter(x=>x>4).length,size95:quant(size),accMean:qbar(q),acc95:quant(q),acc99:quant(q,.99),acc2:q.filter(x=>x>2).length})
}
function state(){
 return {changes:[],speeds:[],size:[],rows:[]}
}
function push(s,previous,boxes){
 const here=new Map()
 for(const b of boxes){
  if(b.estimateAlpha!=null)continue
  const v=previous.get(b.id),p=[b.x,b.y,b.x+b.w,b.y+b.h],t={p}
  if(v){
   t.d=p.map((x,i)=>x-v.p[i])
   s.speeds.push(Math.max(...t.d.map(Math.abs)))
   s.size.push(Math.max(Math.abs(t.d[2]-t.d[0]),Math.abs(t.d[3]-t.d[1])))
   if(v.d)s.changes.push(Math.max(...t.d.map((x,i)=>Math.abs(x-v.d[i]))))
  }
  here.set(b.id,t)
 }
 return here
}
function sim(step,lag,hz=60){
 const data=Classes.map(state)
 for(const item of items){
  // The first frame of the video and the first after the 32 s cut have no history.
  if([0,800].includes(item.frame))continue
  const start=item.frame-30,end=item.frame
  for(let phase=0;phase<step;phase++){
   const tracker=new Tracker(),motion=new Motion(),views=Classes.map(C=>new C())
   const prev=views.map(v=>{v.motion=motion;return new Map()})
   let index=start-1,res
   const ticks=Math.round((end-start)/25*hz)
   for(let k=0;k<=ticks;k++){
    const elapsed=k/hz
    while(index<Math.min(end,start+Math.floor(elapsed*25+1e-6))){
     const f=++index,t=f/25
     assert(!motion.pushGray(grays.get(f),256,144,t))
     const sample=f-lag
     if(sample>=start&&(sample-start)%step===phase){
      const detections=tracker.update(boxes[sample].map(dims),sample/25)
      for(const view of views)view.observe(detections,sample/25,.4,.4,t)
     }
    }
    const time=start/25+elapsed
    res=views.map((v,i)=>{
     const shown=v.frame(time)
     if(elapsed>=.4)prev[i]=push(data[i],prev[i],shown)
     return shown
    })
    for(let i=1;i<res.length;i++){
     assert.equal(res[i].length,res[0].length)
     for(const [j,b]of res[i].entries()){
      assert.equal(b.id,res[0][j].id)
      assert.equal(b.estimateAlpha,res[0][j].estimateAlpha)
      assert.equal(b.score,res[0][j].score)
      assert.equal(b.trail,res[0][j].trail)
      assert.ok(Number.isFinite(b.x+b.y+b.w+b.h))
     }
    }
   }
   assert.equal(index,end)
   for(const [i,d] of data.entries())d.rows.push(match(item,res[i]))
  }
 }
 return {v21:stats(data[0]),'v21.1':stats(data[1])}
}

async function main(){
 const results=[]
 await extract('gray',256,144)
 for(source of [512,384]){
  boxes=await extract('rgba',source,source*9/16)
  const raw=sum(items.map(r=>match(r,boxes[r.frame].map(dims))))
  if(source===512){assert.equal(raw.tp,138);assert.equal(raw.fp,3)}
  const runs=[]
  for(const hz of [60,30])for(const step of [3,5,8]){
   const lag=step-1
   runs.push({hz,step,delayMs:lag*40,...sim(step,lag,hz)})
  }
  results.push({source,raw,runs})
 }
 const rounded=(k,v)=>typeof v==='number'?+v.toFixed(6):v
 console.log(JSON.stringify({video:corpus.video_sha256,frames:indices.length,targets:19,results},rounded,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
