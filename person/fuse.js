// Match detections from different grid phases. A single phase gets at most one vote.
function fuse(views,overlap=.45,weight=.5,floor=-1.7){
 const all=views.flatMap((a,i)=>a.map(b=>({...b,i}))).sort((a,b)=>b.score-a.score)
 let out=[]
 while(all.length){
   const seed=all[0],v=new Map()
   for(let b of all)if(!v.has(b.i)&&iou(b,seed)>=overlap)v.set(b.i,b)
   for(let j=all.length-1;j>=0;j--)if(v.get(all[j].i)===all[j])all.splice(j,1)
   let sum=0,x=0,y=0,w=0,h=0,score=0
   for(let b of v.values()){
     let t=Math.exp(weight*(b.score-seed.score))
     sum+=t;x+=t*b.x;y+=t*b.y;w+=t*b.w;h+=t*b.h;score+=b.score
   }
   out.push({x:x/sum,y:y/sum,w:w/sum,h:h/sum,score:(score+(views.length-v.size)*floor)/views.length,label:'person'})
 }
 return out.sort((a,b)=>b.score-a.score)
}
