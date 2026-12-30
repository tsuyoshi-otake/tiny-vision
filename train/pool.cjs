const fs=require('fs'),d=process.env.T7||'/mnt/t7'
const {fuse,iou}=Function(fs.readFileSync('person/grid.js')+'\n'+fs.readFileSync('person/fuse.js','utf8').replace('score:(score+(views.length-v.size)*floor)/views.length','score:pool([...v.values()].map(b=>b.score),views.length)')+';return {fuse,iou}')()
const rows=[0,1,2,3].flatMap(i=>JSON.parse(fs.readFileSync(d+'/views'+i+'.json'))).sort((a,b)=>a.i-b.i)
function run(n,ov,wt,floor){
 let predictions=rows.map(r=>{
  let seen=new Set(),scores=[]
  for(let b of fuse(r.views.slice(0,n),ov,wt,floor)){
   let hit=-1,u=.5
   r.gt.forEach((g,i)=>{const s=iou(b,g);if(!seen.has(i)&&s>=u){hit=i;u=s}})
   if(hit>=0)seen.add(hit)
   else if(r.ignore.some(g=>iou(g,b)>=.5))continue
   scores.push([b.score,hit>=0])
  }
  return {scores,bg:r.bg}
 })
 for(let j=-16;j<=30;j++){
  let t=j/20,tp=0,fp=0,bg=0,images=0
  for(let p of predictions){
   let hits=0
   for(let [s,y] of p.scores){
    if(s<t)break
    if(p.bg){bg++;hits++}
    else if(y)tp++
    else fp++
   }
   if(hits>0)images++
  }
  console.log([n,ov,wt,floor,kind,t,200*tp/(790+tp+fp),200*tp/(790+tp+fp+bg),tp,fp,images,bg].map(x=>+x.toFixed(3)).join(' '))
 }
}
let kind
for(kind=0;kind<7;kind++){
 global.pool=(list,n)=>{
  const sum=list.reduce((a,b)=>a+b,0)
  const a=sum/n,m=list[0],count=list.length
  return [a,(a+m)/2,.75*a+.25*m,a+.25*(count-n),a+.25*(n-count),list.reduce((x,v)=>x+Math.tanh(v*.5),0)*2/n,sum/count-.5*(n-count)][kind]
 }
 for(let n of [2,3])for(let ov of [.35,.45])for(let wt of [.5,1])run(n,ov,wt,0)
}
