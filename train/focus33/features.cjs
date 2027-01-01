// The model ranks only the spatially expanded B branch. The other streams
// supply evidence at the candidate position, without introducing extra boxes.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const {api}=require('../wide26/trace.cjs')
const {nearest}=require('../direct32/features.cjs')
const {table}=require('./views.cjs')
const DIM=36
const clip=z=>Math.max(-5,Math.min(5,z))

function describe(b,base,w,h,groups){
 const cx=b.x+.5*b.w,cy=b.y+.5*b.h,ar=Math.log(b.w/b.h)
 let overlap=0,near=0,row=0,similar=0,inside=0
 for(const a of base){
  const dx=(a.x+.5*a.w-cx)/b.h,dy=(a.y+.5*a.h-cy)/b.h
  const scale=Math.exp(-5*Math.log(a.h/b.h)**2)
  const aligned=scale*Math.exp(-10*dy*dy)
  similar+=scale
  near=Math.max(near,aligned*Math.exp(-dx*dx))
  row+=aligned
  overlap=Math.max(overlap,api.iou(a,b))
  const x=Math.max(0,Math.min(b.x+b.w,a.x+a.w)-Math.max(a.x,b.x))
  const y=Math.max(0,Math.min(b.y+b.h,a.y+a.h)-Math.max(a.y,b.y))
  inside=Math.max(inside,x*y/(b.w*b.h))
 }
 const [old,other,primary,small,warped]=groups.map(g=>nearest(b,g))
 const fields=[Math.log(b.h/75),ar,Math.abs(ar+.8),cy/h,
  Math.min(1,b.x/b.w,(w-b.x-b.w)/b.w),Math.min(1,b.y/b.h,(h-b.y-b.h)/b.h),
  overlap*3,inside,near,Math.log1p(row),Math.log1p(similar),Math.log1p(base.length)]
 const q=old.match||b
 fields.push(clip(b.score),clip(b.head),clip(b.patch),clip(b.q),clip(b.peak),
  b.strength,b.mass,b.votes,old.best*clip(q.score),
  old.best*clip(b.score-q.score),old.best*clip(4*Math.log(q.w/b.w)),
  old.best*clip(4*Math.log(q.h/b.h)))
 for(const r of [old,other,primary,small,warped])fields.push(r.best,r.confidence)
 fields.push(other.best*clip(other.match?.score??0),
  Math.max(primary.confidence,small.confidence,warped.confidence))
 const x=Float32Array.from(fields)
 assert(x.length===DIM&&x.every(Number.isFinite))
 return {b,x,overlap,old:old.best}
}

function features(g,w,h,views,mask,side=g.side[0]){
 const base=g.original.filter(b=>b.score>=.7)
 const groups=[g.legacy,g.a,g.original,mask&1?views[0]:[],mask&2?views[1]:[]]
 const items=side.map(b=>describe(b,base,w,h,groups))
 const support=base.map(b=>[b,...[g.legacy,side,g.a,...groups.slice(3)].map(group=>nearest(b,group).best)])
 return {base,legacy:g.legacy,support,items}
}
function cached(root,split,row,hash,views=true){
 const read=s=>JSON.parse(fs.readFileSync(path.join(root,split+s,row.id+'.bin')))
 const g=read('')
 assert.equal(g.id,row.id)
 assert.deepEqual(g.hashes,[hash])
 const v=views?read('-views'):{id:row.id,table:table(3),views:[[],[]]}
 assert.equal(v.id,row.id)
 assert.deepEqual(v.table,table(3))
 return {g,views:v.views}
}
module.exports={features,cached,DIM}
