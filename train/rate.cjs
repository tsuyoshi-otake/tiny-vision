const fs=require('fs'),d=process.env.T7||'/mnt/t7'
const {consensus,iou}=Function(fs.readFileSync('experiments/detector.js','utf8')+';return {consensus,iou}')()
function data(name){
 let rows=[]
 for(let [i,k] of ['dev4','dev','dev5','bgdev6'].entries()){
  for(let r of JSON.parse(fs.readFileSync(d+'/'+name+k+'.json'))){
   r.part=i
   r.raw=r.z.map(([x,y,w,h,score,s])=>({x:x-w*.5,y:y-h*.5,w,h,score,s}))
   rows.push(r)
  }
 }
 return rows
}
function evaluate(rows,cfg){
 const all=[],g=[0,0,0,0]
 for(let [idx,r] of rows.entries()){
  let seen=new Set()
  g[r.part]+=r.gt.length
  for(let b of consensus(r.raw,r.width,r.height,{threshold:.7,...cfg})){
   let high=.5,hit=-1
   for(let i=0;i<r.gt.length;i++){
    let o=iou(b,r.gt[i]);if(o>=high&&!seen.has(i)){hit=i;high=o}
   }
   if(hit>=0)seen.add(hit)
   else if(r.ignore.some(e=>iou(e,b)>=.5))continue
   all.push([b.score,+(hit>=0),r.part,idx])
  }
 }
 const bgs=new Set(),total=g.reduce((x,y)=>x+y),tp=[0,0,0,0],n=[0,0,0,0];let best=0,top=0,overall,primary
 all.sort((a,b)=>b[0]-a[0])
 let t=0,m=0
 for(let [s,k,h,id]of all){
  tp[h]+=k;n[h]++;if(h==3)bgs.add(id)
  t+=k;m++
  const f=200*t/(total+m-n[3]),v=200*t/(total+m)
  if(f>top||v>best){
   let r=[f,v,s,t,m-t-n[3],bgs.size,n[3],...[0,1,2].map(i=>200*tp[i]/(g[i]+n[i]))].map(a=>+a.toFixed(3)).join(' ')
   if(f>top){top=f;primary=r}
   if(v>best){best=v;overall=r}
  }
 }
 return [primary,overall]
}
for(let name of process.argv.slice(2)){
 const a=data(name)
 for(let [v,ct,c,pr,y,solo]of [[1,.4,.12,.2,.5,.6],[1,.4,.12,.2,.5,.2],[.6,.25,.12,.2,.5,.25],[.4,.25,.12,.2,.5,.15],[.6,.3,.1,.1,.2,0],[.65,.2,.1,.35,.3,.4],[1,.4,.12,.45,.5,.25],[1.5,.4,.15,.4,.6,.4],[2,.6,.2,.4,.6,.7],[.1,.1,.1,0,0,0]]){
  let [a1,a2]=evaluate(a,{vote:v,context:ct,correction:c,prior:pr,vertical:y,solo})
  console.log(name,[v,ct,c,pr,y,solo].join(','),a1,' | ',a2)
 }
}
