const fs=require('fs'),d=process.env.T7||'/mnt/t7'
const {fuse,iou}=Function(fs.readFileSync('person/grid.js')+'\n'+fs.readFileSync('person/fuse.js')+';return {fuse,iou}')()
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
  console.log([n,ov,wt,floor,t,200*tp/(790+tp+fp),200*tp/(790+tp+fp+bg),tp,fp,images,bg].map(x=>+x.toFixed(3)).join(' '))
 }
}
run(1,.45,.5,-1.7)
for(let n of [2,3])for(let ov of [.35,.45,.55])for(let wt of [0,.5,1])for(let floor of [-1.7,-.7,0])run(n,ov,wt,floor)
