// The same descriptor is used for learning, development replay and inference.
// No GT, image ID, cohort, or filename is available to the feature code.
'use strict'
const {api,Model,original,digest}=require('./trace.cjs')
const {batch}=require('./batch.cjs')
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const clamp=(x,min,max)=>Math.max(min,Math.min(x,max))
const logit=x=>1/(1+Math.exp(-x))
const score=x=>clamp(x,-5,6)
const DIM=115
function vector(model,p,w,h,b,source,views,base,looks){
 const cx=b.x+b.w/2,cy=b.y+b.h/2,ar=b.w/b.h,ratio=Math.log(ar)
 const rel=b.h/h,middle=cy/h-.5
 const edge=Math.min(b.x,w-b.x-b.w)/b.w,top=b.y/b.h,bottom=(h-b.y-b.h)/b.h
 const sm=Math.log(b.h/75),wide=ratio-Math.log(.5)
 const v=[score(b.score),logit(b.score),Math.min(0,b.score),Math.log(rel),rel,sm,
  Math.abs(wide),wide,ar,Math.abs(middle),middle,Math.abs(cx/w-.5),
  clamp(edge,-1,1),clamp(top,-1,1),clamp(bottom,-1,1),+(edge<.05),+(top<.05),+(bottom<.05),
  Math.log1p(base.length),+(base.length===0),+(sm<0),+(ar>.5)]
 const key=[b.x,b.y,b.w,b.h].join(',')
 if(!looks.has(key)){
  const head=api.headLikelihood(p,w,h,b,model.headWeights)
  const patch=model.person.head.score(p,w,h,b,0)
  looks.set(key,[head,patch])
 }
 const [head,patch]=looks.get(key)
 v.push(score(head),logit(head),score(patch),logit(patch),score(head)*rel,score(head)*wide,
  score(b.score)*wide,score(b.score)*rel,score(b.score)*+(sm<0))
 let sum=0,strong=0,agreements=0,maximum=0,close=0,neighborhood=0,aligned=0
 let own=0,group=0,above=0,largest=-10,same=0,siblings=0
 for(const [i,items] of views.entries()){
  let best=0,ref=null,other=0
  for(const a of items){
   const u=api.iou(b,a)
   if(b!==a)other=Math.max(other,u)
   if(u>best){ref=a;best=u}
   if(u>.5&&i<5){
    sum+=u*logit(a.score)
    if(a.score>=.7){strong++;largest=Math.max(largest,a.score)}
   }
   if(i>=5||a.score<.7||u>.25)continue
   const dx=(a.x+.5*a.w-cx)/b.h,dy=(a.y+.5*a.h-cy)/b.h,dh=Math.log(a.h/b.h)
   const mass=Math.exp(-5*dh*dh-9*dy*dy)
   const z=Math.exp(-dx*dx)*mass
   close=Math.max(close,z);neighborhood+=z;aligned+=mass
   above+=Math.exp(-4*dx*dx-4*dh*dh)*+(dy<0)
   same+=Math.exp(-5*dh*dh)
   siblings=Math.max(siblings,mass)
   group++
  }
  const z=ref?score(ref.score):0
  v.push(+(source===i),best,best*z,best*logit(z),+(best>.5&&ref.score>=.7),best*best,
    best*(ref?Math.log(ref.w/b.w):0),best*(ref?Math.log(ref.h/b.h):0))
  if(i!==source&&i<5){maximum=Math.max(maximum,best);agreements+=best}
  if(i>=5){
   const a=ref||{}
   v.push(...[a.peak,a.strength,a.mass,a.votes,a.patch,a.q].map(x=>best*score(x||0)))
  }
  if(source===i)own=other
 }
 v.push(own,sum,Math.log1p(sum),strong,Math.log1p(strong),agreements,maximum,close,
   Math.log1p(neighborhood),Math.log1p(aligned),Math.log1p(above),Math.log1p(same),siblings,
   Math.log1p(group),score(largest),+(strong===0))
 assert.equal(v.length,DIM)
 return Array.from(Float32Array.from(v))
}
function generate(model,p,w,h,grid,other,index,mask=127){
 const views=[grid.original,...other,grid.legacy,grid.wide[index]].map((v,i)=>mask&(1<<i)?v:[])
 const base=grid.original.filter(b=>b.score>=.7),looks=new Map(),rows=[]
 model.accelerate(p,w,h,()=>{
  for(const [source,view] of views.entries())for(const b of view){
   if(!(b.w>0&&b.h>0))continue
   const x=vector(model,p,w,h,b,source,views,base,looks)
   rows.push({b,source,x})
  }
 })
 return rows
}
function prep(gridDir,viewsDir,headPath,index='0',mask='127'){
 const model=new Model(original),hash=digest(fs.readFileSync(headPath))
 return (row,p)=>{
  const load=dir=>JSON.parse(fs.readFileSync(path.join(dir,row.id+'.bin')))
  const grid=load(gridDir),alt=load(viewsDir)
  assert.equal(grid.id,row.id);assert.equal(alt.id,row.id)
  assert.deepEqual(alt.table,require('./views.cjs').defaults)
  assert.equal(grid.hashes[+index],hash)
  assert.equal(grid.settings.ratio[+index],[.74,.37][+index])
  assert.equal(grid.settings.limit,60)
  assert.equal(grid.settings.cap,20)
  const rows=generate(model,p,row.width,row.height,grid,alt.views,+index,+mask)
  const meta={id:row.id,hash,mask:+mask,boxes:rows.map(({b,source})=>[b.x,b.y,b.w,b.h,b.score,source])}
  const data=new Float32Array(rows.length*DIM)
  rows.forEach(({x},i)=>data.set(x,i*DIM))
  return Buffer.concat([Buffer.from(JSON.stringify(meta)+'\n'),Buffer.from(data.buffer)])
 }
}
module.exports={generate,prep,DIM}
if(require.main===module)batch(__filename,prep).catch(e=>{console.error(e);process.exitCode=1})
