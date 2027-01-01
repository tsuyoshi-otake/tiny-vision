// Materialize the new verifier's training set from the frozen ranker, including
// eligible low confidence boxes and imperfectly localized positives.
'use strict'
const {weights,nominate}=require('./expand.cjs')
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const [source,dir,out]=process.argv.slice(2)
const labels=JSON.parse(fs.readFileSync(path.join(source,'labels.json')))
const m=weights(),frames=[]
for(const key of ['train0','train1','train2','dev0']){
 const {meta}=JSON.parse(fs.readFileSync(path.join(dir,key+'.json')))
 const b=fs.readFileSync(path.join(dir,key+'.bin'))
 const v=new Float32Array(b.buffer,b.byteOffset,b.length/4)
 let i=0
 for(const {i:id,flip,stats} of meta){
  const g=labels[id],rows=[]
  for(let j=0;j<stats.candidates;j++,i+=210){
   assert.equal(v[i+208],id);assert.equal(v[i+209],+flip)
   const x=v.subarray(i+4,i+208)
   if(m.prior(x)>=-6)rows.push({box:v.subarray(i,i+4),x})
  }
  const boxes=nominate(rows,m,g.width,g.height)
  for(const b of boxes)b.features=[b.a,b.quality,b.prior,...Array(33).fill(0)]
  frames.push({i:id,flip,boxes})
 }
 assert.equal(i,v.length)
}
frames.sort((a,b)=>a.flip-b.flip||a.i-b.i)
console.log('frames',frames.length,'candidates',frames.reduce((s,f)=>s+f.boxes.length,0))
fs.writeFileSync(out,JSON.stringify(frames))
