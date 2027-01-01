// Cross-tabulate pre-decision candidate coverage on the same 170 people.
// The wide26 ablation needs its proposal and transform caches.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {load}=require('./features.cjs')
const {unpack}=require('./detector.cjs')
const [manifest,old,warps,current,model]=process.argv.slice(2)
const c=unpack(fs.readFileSync(model)),rows=JSON.parse(fs.readFileSync(manifest))
assert.equal(rows.length,617)
const counts={both:0,wideOnly:0,tailOnly:0,neither:0,tailOnlyAfterCount:0,tailOnlyAfterOverlap:0}
for(const row of rows){
 const read=dir=>JSON.parse(fs.readFileSync(path.join(dir,row.id+'.bin')))
 const g=read(old),v=read(warps),n=load(current,row,c.hash)
 assert.equal(g.id,row.id)
 assert.equal(v.id,row.id)
 assert.equal(g.settings.ratio[0],.74)
 const base=n.original.filter(b=>b.score>=.7)
 for(const b of row.gt){
  if(b.h>=75||b.w/b.h<=.37*Math.exp(.6))continue
  const hit=q=>api.iou(b,q)>=.5
  const before=[g.original,g.legacy,g.wide[0],...v.views].some(s=>s.some(hit))
  const after=[n.original,n.legacy,n.side].some(s=>s.some(hit))
  counts[before?(after?'both':'wideOnly'):(after?'tailOnly':'neither')]++
  if(after&&!before&&base.length>=c.minimum){
   counts.tailOnlyAfterCount++
   counts.tailOnlyAfterOverlap+=n.side.some(q=>hit(q)&&!base.some(a=>api.iou(q,a)>=c.overlap/100))
  }
 }
}
assert.equal(counts.tailOnly+counts.neither,94)
console.log(JSON.stringify(counts,null,2))
