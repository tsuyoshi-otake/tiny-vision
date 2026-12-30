// Re-score a locked model on development data only. No candidate generation changes.
const fs=require('fs'),d=process.env.T7||'/mnt/t7'
const {fuse,iou,peers}=Function(fs.readFileSync('person/grid.js')+'\n'+fs.readFileSync('person/fuse.js')+'\n'+fs.readFileSync('person/peer.js')+';return {fuse,iou,peers}')()
const rows=[0,1,2,3].flatMap(i=>JSON.parse(fs.readFileSync(d+'/views'+i+'.json'))).sort((a,b)=>a.i-b.i)
if(rows.length!==629||rows.some((r,i)=>r.i!==i))throw Error('invalid inputs')
const post=fs.readFileSync('person/post.bin')
const [n,ov,wt,floor,cut,gain,scale]=post.subarray(-7)
for(let [key,a,b] of [['dev4',0,150],['dev',150,199],['dev5',199,449],['bgdev6',449,629]]){
 const outputs=rows.slice(a,b).map(r=>{
  let seen=new Set(),scores=[]
  for(let z of peers(fuse(r.views.slice(0,n),ov/100,wt/100,-floor/100),gain/100,(scale-128)/100)){
   let adjusted=z.score-(cut-100)/100+.7
   if(adjusted<.7)break
   let hit=-1,u=.5
   r.gt.forEach((g,i)=>{const s=iou(z,g);if(!seen.has(i)&&s>=u){hit=i;u=s}})
   if(hit>=0)seen.add(hit)
   else if(r.ignore.some(g=>iou(g,z)>=.5))continue
   scores.push([adjusted,+(hit>=0)])
  }
  return {id:r.id,gt:r.gt.length,scores}
 })
 fs.writeFileSync('results/cal-'+key+'.json',JSON.stringify(outputs))
}
