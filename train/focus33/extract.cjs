// Calibration labels are made after the v25.3 boxes and the legacy
// recovery rule. There is one example per eligible generated B peak.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const {api,digest}=require('../wide26/trace.cjs')
const {score}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {recover}=require('../direct32/detector.cjs')
const {features,cached}=require('./features.cjs')
const stable=require('../direct32/results/training.json').training.stable.at(-1).sha256
const defaults={peers:3,margin:100,limit:10}
function examples(row,g,views,mask){
 const obs=features(g,row.width,row.height,views,mask)
 const lite=recover(obs,defaults),known=hits(row,lite,score(row,lite))
 const missing=row.gt.filter((_,i)=>!known.has(i))
 const covered=missing.map(gt=>g.legacy.some(b=>api.iou(b,gt)>=.5))
 const hasStanding=row.gt.some(gt=>gt.standing)
 const rows=[],counts=new Map()
 for(const {b,x} of obs.items){
  // No training example for a box that is already occupied.
  if(lite.some(a=>api.iou(a,b)>=.36))continue
  let best=.5,index=-1
  missing.forEach((gt,i)=>{
   const u=api.iou(b,gt)
   if(u>=best){best=u;index=i}
  })
  const y=index>=0
  if(!y&&row.ignore.some(gt=>api.iou(b,gt)>=.5))continue
  const novel=y&&!covered[index]
  const small=y&&missing[index].h<75
  const weight=(row.gt.length&&!hasStanding) ? .4 : 1
  counts.set(index,(counts.get(index)||0)+1)
  rows.push({index,v:[+y,+novel,+small,weight,obs.base.length,Math.log(b.h),Math.log(b.w/b.h),...x]})
 }
 return rows.map(({index,v})=>{
  if(index>=0)v[3]/=Math.sqrt(counts.get(index))
  return v
 })
}
function write(rows,root,masks){
 assert.equal(rows.length,1366)
 assert.equal(rows.reduce((n,r)=>n+r.gt.length,0),4874)
 const hash=digest(fs.readFileSync(path.join(root,'stable/body.bin')))
 assert.equal(hash,stable)
 const files=masks.map(i=>fs.openSync(path.join(root,'samples-'+i+'.bin'),'wx'))
 try{
  for(const [j,row] of rows.entries()){
   const {g,views}=cached(root,'cal',row,hash,masks.some(Boolean))
   for(const [k,mask] of masks.entries()){
    const v=examples(row,g,views,mask)
    if(v.length)fs.writeSync(files[k],Float32Array.from(v.flatMap(a=>[j,...a])))
   }
  }
 }finally{files.forEach(fd=>fs.closeSync(fd))}
}
module.exports={examples,defaults,stable}
if(require.main===module){
 const [manifest,root,...masks]=process.argv.slice(2)
 write(JSON.parse(fs.readFileSync(manifest)),root,masks.map(Number))
}
