// node bench/shibuya24.cjs > results/shibuya24.json
// Training/demo frames only. Measure independent video detections, before tracking.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),{execFileSync}=require('node:child_process')
const root=path.resolve(__dirname,'..')
const read=file=>fs.readFileSync(path.join(root,file))
const sha=b=>createHash('sha256').update(b).digest('hex')
const corpus=JSON.parse(read('corpus/shibuya.json'))
const items=corpus.items.filter(r=>Number.isInteger(r.frame))
assert.equal(items.length,21)
const W=512,H=288,warmup=3,trials=2
const options={fast:true,extended:false,time:null,threshold:.7}
// --v25 checks lossless model replacement on the same annotated frames.
const check=process.argv.includes('--v25')
const tags=check?['v24','v25']:['v23','v24'],models={},results={}
for(const tag of tags){
 const js='release/tiny-vision-5k-'+tag+'.js',weights=read('release/vision-5k-'+tag+'.bin')
 const Model=require(path.join(root,js))
 models[tag]=new Model(weights)
 results[tag]={js:sha(read(js)),weights:sha(weights),bytes:weights.length,simd:!!models[tag].person.net.wasm}
}

function decode(){
 const files=['init.mp4',...Array.from({length:11},(_,i)=>'view'+String(i).padStart(2,'0')+'.m4s')]
 const video=Buffer.concat(files.map(f=>read('samples/shibuya/'+f)))
 assert.equal(sha(video),corpus.video_sha256)
 const select=items.map(r=>'eq(n\\,'+r.frame+')').join('+')
 const bytes=execFileSync('ffmpeg',['-nostdin','-v','error','-threads','1','-filter_threads','1',
  '-i','pipe:0','-vf','select='+select+',scale=512:288:flags=bilinear,format=rgba',
  '-fps_mode','passthrough','-f','rawvideo','-threads','1','pipe:1'],{input:video,maxBuffer:32*1024*1024})
 const stride=W*H*4
 assert.equal(bytes.length,stride*items.length)
 return items.map((r,i)=>{
  if(i)assert.ok(r.frame>items[i-1].frame)
  return bytes.subarray(i*stride,(i+1)*stride)
 })
}

function intersection(a,b){
 return Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*
        Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
}
function match(item,boxes){
 const [w,h]=item.size
 const scale=([x,y,r,b])=>({x:x*W/w,y:y*H/h,w:(r-x)*W/w,h:(b-y)*H/h})
 const gt=item.boxes.map(scale),ignore=item.ignore.map(scale),seen=new Set()
 let fp=0,ignored=0
 for(const b of boxes.slice().sort((a,b)=>b.score-a.score)){
  let k=-1,best=.5
  gt.forEach((g,i)=>{
   const z=intersection(b,g),u=z/(b.w*b.h+g.w*g.h-z)
   if(!seen.has(i)&&u>=best){k=i;best=u}
  })
  if(k>=0)seen.add(k)
  else if(ignore.some(g=>intersection(b,g)>=.5*b.w*b.h))ignored++
  else fp++
 }
 const out={people:gt.length,detections:boxes.length,tp:seen.size,fp,ignored}
 assert.equal(out.detections,out.tp+fp+ignored)
 // Count overlapping groups after the global one-to-one assignment.
 for(const key of ['edge','occluded','small','inputSmall']){
  const members=item.boxes.map((b,i)=>key==='small'?b[3]-b[1]<75:key==='inputSmall'?gt[i].h<75:b.includes(key))
  out[key]=members.filter(Boolean).length
  out[key+'TP']=members.filter((v,i)=>v&&seen.has(i)).length
 }
 return out
}
const predictions=new Map(),frames=decode(),rows=items.map(r=>({frame:r.frame}))
for(const p of frames.slice(0,warmup))for(const tag of tags)models[tag].run(p,W,H,options)
// Reverse the order on the second pass. Count each person just once.
for(let trial=0;trial<trials;trial++)for(const [i,p] of frames.entries()){
 for(const tag of (trial+i)%2?tags.slice().reverse():tags){
  const start=performance.now()
  const boxes=models[tag].run(p,W,H,options)
  const ms=performance.now()-start
  if(check){
   if(predictions.has(i))assert.deepEqual(boxes,predictions.get(i),'different boxes on frame '+items[i].frame)
   else predictions.set(i,boxes)
  }
  const counts=match(items[i],boxes)
  if(!trial)rows[i][tag]={counts,ms:[]}
  else assert.deepEqual(counts,rows[i][tag].counts)
  rows[i][tag].ms.push(ms)
 }
}
const median=sorted=>(sorted[sorted.length/2-1]+sorted[sorted.length/2])/2
for(const tag of tags){
 const counts={}
 for(const row of rows)for(const [k,v] of Object.entries(row[tag].counts))counts[k]=(counts[k]||0)+v
 const ms=rows.flatMap(r=>r[tag].ms).sort((a,b)=>a-b)
 const timing={n:ms.length,median_ms:median(ms),p95_ms:ms[Math.ceil(ms.length*.95)-1]}
 results[tag]={...results[tag],counts,recall:counts.tp/counts.people,timing}
}
const pairedRatio=median(rows.flatMap(r=>r[tags[1]].ms.map((v,i)=>v/r[tags[0]].ms[i])).sort((a,b)=>a-b))
const settings={width:W,height:H,warmup,trials,options,iou:.5,ignoreIoA:.5}
const inputs={video:corpus.video_sha256,labels:sha(read('corpus/shibuya.json')),node:process.version,
 ffmpeg:execFileSync('ffmpeg',['-version'],{encoding:'utf8'}).split('\n')[0]}
process.stdout.write(JSON.stringify({inputs,settings,results,pairedRatio,rows})+'\n')
