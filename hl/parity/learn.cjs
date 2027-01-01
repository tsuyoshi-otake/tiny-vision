// Exact offline replay of each legal scan order. No test image or GT is read.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const sharp=require('sharp'),sha=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const [root,dir]=process.argv.slice(2)
const read=f=>fs.readFileSync(path.join(__dirname,f))
const js=read('../../release/tiny-vision-5k-v26.2.js').toString()
const src=js.replace('return {decode,run,transformed,support}',()=>read('needs-last.js')+'\n'+read('needs-pair.js')+
 '\nreturn {decode,needsThird,needsLast,needsPair}')
const {decode,needsThird,needsLast,needsPair}=Function('module',src+'\nreturn photoMix')({})
const c=decode(read('../../release/vision-5k-v26.bin'))
const orders=[]
for(let a=1;a<=4;a++)for(let b=1;b<=4;b++)if(a!==b)orders.push([...[1,2,3,4].filter(i=>i!==a&&i!==b),a,b])
const fields=['count','weak','tall','width','height','area','landscape','edges','luma','contrast','vertical','horizontal','balance']
function features(p,w,h,base){
 let lo=1020,hi=0,sum=0,x=0,y=0
 const l=i=>p[i]+2*p[i+1]+p[i+2]
 for(let i=1;i<=128;i++){
  const u=Math.imul(i,0x9e3779b1)>>>0
  const j=4*((u>>>16)%(h-1)*w+(u&65535)%(w-1)),v=l(j)
  lo=Math.min(v,lo);hi=Math.max(v,hi);sum+=v
  x+=Math.abs(v-l(j+4));y+=Math.abs(v-l(j+4*w))
 }
 return [base.length,base.filter(b=>b.h>=100&&b.score<2).length,base.filter(b=>b.h>=100).length,
  w,h,w*h,+(w>h),Math.floor((x+y)/256),sum>>>7,hi-lo,x>>>7,y>>>7,(x-y)>>7]
}
async function load(){
 const dev=JSON.parse(fs.readFileSync(path.join(root,'labels.json'))).filter((_,i)=>i%10===0)
 assert.equal(dev.length,180)
 const rows=[]
 for(const {id} of dev){
  const key=String(id).padStart(12,'0')
  const {jpeg,w,h,work,views}=JSON.parse(fs.readFileSync(path.join(dir,key+'.json')))
  const buf=fs.readFileSync(path.join(root,'data',key+'.jpg'))
  assert.equal(sha(buf),jpeg)
  const p=await sharp(buf).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  const base=views?views[0].filter(b=>b.score>=.7):[]
  const vector=features(p,w,h,base)
  const cost=work.map(v=>v.cells)
  const without=(...ids)=>views.map((v,i)=>ids.includes(i)?[]:v)
  const all=cost.reduce((a,b)=>a+b,0)
  const orig=all-(views&&!needsThird(without(3),base,c)?cost[3]:0)
  // Reuse the two common streams when the optional fine branch changes.
  cost[1]-=work[1].common-work[1].extra
  const alternatives=orders.map(([i,j,a,b])=>{
   if(!views)return [cost[0],0]
   let cells=cost[0]+cost[i]+cost[j]
   if(!needsPair(without(a,b),base,c,a,b))return [cells,2]
   cells+=cost[a]
   if(!needsLast(without(b),base,c,b))return [cells,1]
   return [cells+cost[b],0]
  })
  rows.push({id,vector,orig,alternatives})
 }
 return rows
}
// Enumerate depth-one programs with minimum leaf support. Hash ties in
// deterministic 32-bit wraparound order. Prefer a fixed order on exact ties.
function solve(rows){
 const base=rows.reduce((s,x)=>s+x.orig,0)
 const costs=orders.map((_,k)=>rows.reduce((s,r)=>s+r.alternatives[k][0],0))
 const best=cs=>cs.indexOf(Math.min(...cs))
 let choice={field:-1,cut:0,left:best(costs),right:best(costs),cost:Math.min(...costs)}
 let count=orders.length
 const rank=(f,t)=>(Math.imul(f+1,0x9e3779b1)^Math.imul(t,0x85ebca6b))>>>0
 for(let f=0;f<fields.length;f++){
  const sorted=rows.slice().sort((a,b)=>a.vector[f]-b.vector[f])
  const left=costs.map(()=>0)
  for(let i=1;i<sorted.length;i++){
   left.forEach((_,j)=>left[j]+=sorted[i-1].alternatives[j][0])
   const t=sorted[i-1].vector[f]
   if(i<24||sorted.length-i<24||t===sorted[i].vector[f])continue
   const right=costs.map((x,j)=>x-left[j])
   const a=best(left),b=best(right),total=left[a]+right[b]
   count+=orders.length**2
   if(total<choice.cost||(total===choice.cost&&choice.field>=0&&rank(f,t)<rank(choice.field,choice.cut)))
    choice={field:f,cut:t,left:a,right:b,cost:total}
  }
 }
 return {base,costs,count,choice}
}
function replay(rows,{field,cut,left,right}){
 let base=0,cells=0,skip=[0,0,0]
 for(const r of rows){
  const [n,k]=r.alternatives[field<0||r.vector[field]<=cut?left:right]
  base+=r.orig;cells+=n;skip[k]++
 }
 return {base,cells,skip}
}
load().then(rows=>{
 const valid=rows.filter((_,i)=>i%5===0),train=rows.filter((_,i)=>i%5!==0)
 const pre=solve(train),full=solve(rows),{field,cut,left,right}=full.choice
 const result={grid:'sum of U*V per actual grid, including padding, counting a shared scan once',
  data:sha(JSON.stringify(rows)),orders,fields,development:rows.length,
  crossCheck:{train:train.length,test:valid.length,chosen:pre.choice,result:replay(valid,pre.choice)},
  ...full,policy:{feature:fields[field]??'constant',cut,left:orders[left],right:orders[right]},
  fitted:replay(rows,full.choice)}
 console.log(JSON.stringify(result,null,2))
}).catch(e=>{console.error(e);process.exitCode=1})
