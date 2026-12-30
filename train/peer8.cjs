const fs=require('fs'),dir=process.env.T7||'/mnt/t8/joint'
const {fuse,iou,peers}=Function(['grid','fuse','peer'].map(k=>fs.readFileSync('person/'+k+'.js')).join('\n')+';return {fuse,iou,peers}')()
const rows=[0,1,2,3].flatMap(i=>JSON.parse(fs.readFileSync(dir+'/views'+i+'.json'))).sort((a,b)=>a.i-b.i)
for(const n of [2,3])for(const w of [0,1])for(const ov of [.4,.5]){
 const b=rows.map(r=>fuse(r.views.slice(0,n),ov,w,0))
 for(const gain of [-.4,0,.4,.8,1.2,1.6])for(const scale of [-.4,-.2,0,.2,.4]){
   let stuff=rows.map((r,i)=>{
    let seen=new Set(),s=[]
    for(const d of peers(b[i],gain,scale)){
     let high=.5,k=-1
     r.gt.forEach((g,j)=>{let u=iou(g,d);if(!seen.has(j)&&u>=high){k=j;high=u}})
     if(k>=0)seen.add(k)
     else if(r.ignore.some(g=>iou(g,d)>=.5))continue
     s.push([d.score,+(k>=0)])
    }
    return {bg:r.bg,s}
   })
   for(let j=3;j<=25;j++){
    let t=j/20,tp=0,fp=0,bg=0,photos=0
    for(let r of stuff){
     let hits=0
     for(let [score,y] of r.s){
      if(score<t)break
      if(r.bg)hits++
      else if(y)tp++
      else fp++
     }
     photos+=+(hits>0);bg+=hits
    }
    console.log([n,w,ov,gain,scale,t,200*tp/(790+tp+fp),200*tp/(790+tp+fp+bg),tp,fp,photos,bg].map(x=>+x.toFixed(3)).join(' '))
   }
 }
}
