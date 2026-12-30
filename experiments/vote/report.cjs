const fs=require('fs')
function iou(a,b){
 const z=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
 return z/(a.w*a.h+b.w*b.h-z||1)
}
function report(mode){
 const rows=fs.readFileSync(mode+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
 if(rows.length!==629)throw Error('incomplete '+mode)
 let gt=0,tp=0,fp=0,bg=0,boxes=0,small=0,upper=0,hard=0,sm=0,up=0,ha=0,hit=0
 const hardflags=(b,H)=>[b.h<.25*H,b.y+b.h*.5<.4*H]
 for(let r of rows){
  let a=r.b
  if(!mode.startsWith('vote'))a=a.map(b=>({...b,score:b.q[0]+b.q[1]+Math.max(-.5,Math.min(.5,1.5*Math.log(b.e/72)))})).filter(b=>b.score>=-.6).sort((a,b)=>b.score-a.score)
  if(r.key==='bgdev6'){bg+=+(a.length>0);boxes+=a.length;continue}
  gt+=r.gt.length
  for(let g of r.gt){
   let [s,u]=hardflags(g,r.H);small+=+s;upper+=+u;hard+=+(s||u)
  }
  const seen=new Set()
  for(let b of a){
   let high=.5,j=-1
   r.gt.forEach((g,k)=>{let u=iou(g,b);if(u>=high&&!seen.has(k)){high=u;j=k}})
   if(j>=0){
    tp++;hit+=high;seen.add(j)
    let [s,u]=hardflags(r.gt[j],r.H);sm+=+s;up+=+u;ha+=+(s||u)
   }else if(!r.ig.some(g=>iou(g,b)>=.5))fp++
  }
 }
 const f=200*tp/(gt+tp+fp),both=200*tp/(gt+tp+fp+boxes)
 console.log(mode,{gt,tp,fp,f,both,bg,boxes,sm,small,up,upper,ha,hard,meanIoU:hit/tp})
}
for(let name of process.argv.slice(2))report(name)
