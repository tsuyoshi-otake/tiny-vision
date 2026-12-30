// Frozen v12 diagnostic, run from the repository root.
// node eval/stages.cjs path/to/pose11/val8.json output.json
// Optional RGBA points to the directory containing val8<12-digit ID>.rgba.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const [input,dest]=process.argv.slice(2)
if(!dest)throw Error('Expected pose11/val8.json and an output path')
const read=file=>fs.readFileSync(file,'utf8')
const rows=JSON.parse(read(input)),ref=JSON.parse(read('results/v12-val8.json')).rows
assert.equal(rows.length,200)
assert.equal(rows.reduce((n,r)=>n+r.gt.length,0),794)
// Verify the exact 200 images, all 794 noncrowd boxes, and overlapping group tags.
const truth=rows.map(({id,width,height,gt})=>[id,width,height,gt.map(
 ({x,y,w,h,small,near,seated,standing})=>[x,y,w,h,small,near,seated,standing])])
assert.equal(require('node:crypto').createHash('sha256').update(JSON.stringify(truth)).digest('hex'),
 '2896bf1991c56e3da7768ae9561bb8cc1645d7e881cbf8404855f9cc15158151')
const rgba=process.env.RGBA
const sharp=rgba?null:require('sharp')
if(sharp){sharp.concurrency(1);sharp.cache(false)}

let source=read('release/tiny-vision-5k-v12.js')
function before(anchor,code){
 assert.equal(source.split(anchor).length,2,anchor)
 source=source.replace(anchor,code+'\n '+anchor)
}
// Gather candidates where each branch of the frozen code makes its score
// and overlap decisions. Some earlier gates (e.g. duplicate tests) still apply.
before('let kept=base.slice()', 'trace.offer(normal.concat(extra))')
before('if(score>=.7)add.push({...candidate,score})', "trace.mark('offered',[candidate])")
before('const accepted=[]','trace.offer(extra)')
before('if(z>=0)candidates.push({...b,score:.7+z})',"trace.mark('offered',[b]);if(z>=0)trace.mark('qualified',[b])")

const trace={
 offer(boxes){
  this.mark('offered',boxes)
  this.mark('qualified',boxes.filter(b=>b.score>=.7))
 },
 mark(stage,boxes,view='image'){
  const sets=this.hits
  const names=view==='image'?[stage]:[stage,view+'/'+stage]
  for(const name of names){
   if(!sets[name])sets[name]=new Set()
   this.counts[name]=(this.counts[name]||0)+boxes.length
  }
  if(!boxes.length)return
  for(const [i,g] of this.row.gt.entries()){
   if(sets[names.at(-1)].has(i))continue
   if(boxes.some(b=>iou(b,g)>=.5))for(const name of names)sets[name].add(i)
  }
 }
}
// Map each scan back into input coordinates using the same inverse transform
// as inference. The wide, border and detail passes use visible intersections.
const {TinyVision,iou}=Function('module','trace',source+`
let name='normal',unproject=b=>b
function wrap(fn,view,inverse){
 return (net,p,w,h,...args)=>{
  const old=name,map=unproject
  name=view
  unproject=inverse(w,h,...args)
  const result=fn(net,p,w,h,...args)
  name=old;unproject=map
  return result
 }
}
wideView=wrap(wideView,'wide',(w,h,minH,fast,cfg)=>{
 const scale=Math.round(w*(cfg[0]/100))/w
 return b=>clipPerson(b,w,h,scale)
})
farView=wrap(farView,'far',()=>b=>b)
zoomView=wrap(zoomView,'zoom',()=>b=>({x:b.x/2,y:b.y/2,w:b.w/2,h:b.h/2}))
borderView=wrap(borderView,'border',(w,h,cfg)=>{
 const s=cfg[0]/100,x0=Math.round(w*s*cfg[1]/100),y0=Math.round(h*s*cfg[2]/100)
 return b=>clipPerson({x:(b.x-x0)/s,y:(b.y-y0)/s,w:b.w/s,h:b.h/s},w,h)
})
detailView=wrap(detailView,'detail',(w,h,cfg)=>{
 const sx=cfg[0]/100,sy=cfg[1]/100,angle=cfg[2]/1000
 const W=Math.floor(w*sx),H=Math.floor(h*sy*(cfg[3]/100))
 const sn=Math.sin(angle),cs=Math.cos(angle)
 return b=>{
  const u=(b.x+b.w/2-W/2)/sx,v=(b.y+b.h/2-H/2)/sy
  return clipPerson({x:w/2+cs*u+sn*v-b.w/(2*sx),y:H/(2*sy)-sn*u+cs*v-b.h/(2*sy),w:b.w/sx,h:b.h/sy},w,h)
 }
})
function capture(stage,boxes){
 trace.mark(stage,boxes.map(unproject).filter(b=>b.w>0&&b.h>0),name)
}
const rank=voteRank,group=cluster
voteRank=(net,raw,...args)=>{
 capture('raw',raw)
 const boxes=rank(net,raw,...args)
 capture('voted',boxes)
 return boxes
}
cluster=(sorted,...args)=>{
 capture('top350',sorted)
 const boxes=group(sorted,...args)
 capture('clustered',boxes)
 return boxes
}
return {TinyVision,iou}`)(undefined,trace)
const model=new TinyVision(fs.readFileSync('release/vision-5k-v12.bin'))

function assign(r,boxes){
 const seen=new Set()
 for(const b of boxes){
  let best=.5,k=-1
  r.gt.forEach((g,i)=>{
   const u=iou(b,g)
   if(u>=best&&!seen.has(i)){best=u;k=i}
  })
  if(k>=0)seen.add(k)
 }
 return seen
}

// Counts are per GT. Until 'assigned', one candidate can cover several
// targets. Regressions and clipping can recover previously uncovered targets.
// 'Last' partitions people by the last stage with an IoU match, including
// those never covered. It does not track the lineage of an individual box.
function summarize(events){
 // raw: up to 60 decoded boxes per scale. top350: score cap per view.
 // clustered: weighted centers. voted: after patch, contour and overlap tests.
 // offered and qualified: union across the standard, context and detail
 // branches immediately before and after each branch's score cutoff.
 // final: post-suppression output. assigned: greedy one-to-one match.
 const stages=['raw','top350','clustered','voted','offered','qualified','final','assigned']
 const groups=['all','small','near','seated','standing']
 const views=['normal','wide','far','zoom','border','detail']
 function tally(key,group){
  return events.reduce((n,r,i)=>n+(r.hits[key]||[]).filter(j=>group(rows[i].gt[j])).length,0)
 }
 const report={images:events.length,threshold:.7,iou:.5,stages,groups:{},views:{}}
 for(const key of groups){
  const member=b=>key==='all'||b[key]
  const gt=rows.slice(0,events.length).reduce((n,r)=>n+r.gt.filter(member).length,0)
  const covered=stages.map(stage=>tally(stage,member))
  const last=Array(stages.length+1).fill(0),lost=[],gained=[]
  events.forEach(({hits},i)=>{
   rows[i].gt.forEach((b,j)=>{
    if(!member(b))return
    const seen=stages.map(k=>(hits[k]||[]).includes(j))
    last[seen.lastIndexOf(true)+1]++
    for(let k=1;k<seen.length;k++){
     lost[k-1]=(lost[k-1]||0)+Number(seen[k-1]&&!seen[k])
     gained[k-1]=(gained[k-1]||0)+Number(!seen[k-1]&&seen[k])
    }
   })
  })
  report.groups[key]={gt,covered,last,lost,gained}
 }
 for(const view of views){
  const images=events.filter(r=>view+'/raw' in r.counts).length
  const covered=stages.slice(0,4).map(stage=>tally(view+'/'+stage,()=>true))
  const small=stages.slice(0,4).map(stage=>tally(view+'/'+stage,b=>b.small))
  report.views[view]={images,covered,small}
 }
 return report
}

async function main(){
 const results=[]
 const start=Date.now()
 for(const [i,r] of rows.entries()){
  const key='val8'+String(r.id).padStart(12,'0')
  assert.equal(key,ref[i].key)
  const p=rgba?fs.readFileSync(path.join(rgba,key+'.rgba')):
   await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  trace.row=r;trace.hits={};trace.counts={}
  const boxes=model.run(p,r.width,r.height,{threshold:.7,extended:true,masks:false})
  assert.deepEqual(boxes.map(b=>[b.x,b.y,b.w,b.h,b.score]),ref[i].boxes,key)
  trace.mark('final',boxes)
  trace.hits.assigned=assign(r,boxes)
  results.push({id:r.id,counts:trace.counts,hits:Object.fromEntries(Object.entries(trace.hits).map(([k,v])=>[k,[...v]]))})
  if((i+1)%20===0)console.log(i+1,'images',(Date.now()-start)/1000,'seconds')
 }
 const report=summarize(results)
 assert.equal(report.groups.all.covered.at(-1),367)
 fs.writeFileSync(dest,JSON.stringify(report)+'\n')
}
main().catch(err=>{console.error(err);process.exitCode=1})
