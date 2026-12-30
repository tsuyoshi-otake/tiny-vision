// Reproduce the final comparison of scan patterns and settings.
// Cache only predictions and the boxes used for matching. No check9 data.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),sharp=require('sharp')
const read=fs.readFileSync
const json=p=>JSON.parse(read(p))
const {iou,combineViews,fourViews,phases}=Function(read('release/tiny-vision-3k-v9.js')+';return {iou,combineViews,fourViews,phases}')()
const V8=require('../release/tiny-vision-3k-v8.js')
const weights=read('release/vision-3k-v9.bin')
const groups=[['dev4','dev','dev5','bgdev6'],['check7','bgtest7'],['check8','bgtest8']]
const sizes=[629,450,450]
async function scan(dest){
 const root=process.env.PEOPLE_ROOT||'/tmp/peopledata',teach=process.env.TEACH||'/tmp/teach'
 const det=new V8(read('release/vision-3k-v8.bin')).person
 const params=weights.subarray(2247,2265)
 sharp.cache(false);sharp.concurrency(1)
 let rows=[]
 const box=({x,y,w,h})=>({x,y,w,h})
 for(const group of groups){
  let out=[]
  for(const name of group){
   const inputs=json((name==='dev'?teach:root)+'/'+name+'.json')
   for(const {id,file,gt,ignore=[]} of inputs){
    const {data:p,info:{width:w,height:h}}=await sharp(file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
    const [a,c,d,e]=fourViews(det,p,w,h,64,params)
    const b=det.single(p,w,h,-1.7,64,phases[1])
    const dark=Uint8Array.from(p,v=>Math.round(255*(v/255)**1.65))
    const f=det.single(dark,w,h,-1.7,64,phases[3])
    out.push({id,width:w,height:h,gt:gt.map(box),ignore:ignore.map(box),bg:name.startsWith('bg'),views:[a,b,c,d,e,f]})
    if(out.length%20===0)global.gc?.()
   }
  }
  rows.push(out)
 }
 fs.writeFileSync(dest,JSON.stringify(rows))
}
function score(rows,pred,limit){
 let tp=0,fp=0,bg=0,photos=0,n=0
 for(const [i,r] of rows.entries()){
  n+=r.gt.length
  const seen=new Set()
  for(const b of pred[i]){
   if(b.score<limit)break
   let hi=.5,k=-1
   r.gt.forEach((g,j)=>{const v=iou(g,b);if(v>=hi&&!seen.has(j)){hi=v;k=j}})
   if(k>=0)seen.add(k)
   else if(r.ignore.some(g=>iou(g,b)>=.5))continue
   else if(r.bg)bg++
   else fp++
  }
  tp+=seen.size
  if(r.bg&&pred[i].length&&pred[i][0].score>=limit)photos++
 }
 const f=x=>+(200*tp/(n+tp+fp+x)).toFixed(3)
 return [f(0),f(bg),tp,fp,photos]
}
function select(groups){
 assert.deepEqual(groups.map(x=>x.length),sizes)
 const rows=groups.flat()
 assert.equal(new Set(rows.map(r=>r.id)).size,rows.length)
 let best=null,trials=0
 // 0/1: original phases, 5/6: opposite rotations, 7/8: bright/dark.
 for(const key of ['0567','01567','015678','1567','01568','05678','1578','0678','0178','0156','5678','017','0157','0167']){
  const views=rows.map(r=>Array.from(key,c=>r.views['015678'.indexOf(c)]))
  for(const vote of [35,40,45,50])for(const temp of [50,100])
  for(const iso of [0,35])for(const edge of [0,30]){
   const params=[vote,temp,150,180,105,160,iso,30,175,0,25,40,83,0,0,1,2,edge]
   const a=views.map((v,i)=>combineViews(v,rows[i].width,rows[i].height,.45,params))
   for(let cut=165;cut<=215;cut+=5){
    let offset=0
    const counts=groups.map(g=>{
     const b=score(g,a.slice(offset,offset+g.length),cut/100-1.1-1e-6)
     offset+=g.length
     return b
    })
    const mean=j=>counts.reduce((s,v)=>s+v[j]/3,0)
    const objective=+(mean(0)+.3*mean(1)).toFixed(3)
    trials++
    if(!best||objective>best.objective)best={objective,key,vote,temp,iso,edge,cut,counts}
   }
  }
 }
 console.log(JSON.stringify({trials,best},null,2))
 return best
}
const [mode,dest]=process.argv.slice(2)
if(!dest||!['--scan','--select'].includes(mode))throw Error('Use --scan or --select with a cache path')
if(mode==='--scan')scan(dest).catch(e=>{console.error(e);process.exitCode=1})
else select(json(dest))
