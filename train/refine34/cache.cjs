// Compact cache of frozen candidate-local observations. No annotation access.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const {batch}=require('../wide26/batch.cjs')
const {digest}=require('../wide26/trace.cjs')
const {cached}=require('../focus33/features.cjs')
const {stable}=require('../focus33/extract.cjs')
const {createProbe}=require('./probe.cjs')
const code=digest(fs.readFileSync(path.join(__dirname,'probe.cjs')))
function bank(g,views){return [g.original,g.legacy,g.side[0],g.a,...views]}
const fingerprint=groups=>digest(Buffer.from(JSON.stringify(groups)))
function make(root,split){
 const probe=createProbe()
 return (row,p)=>{
  const {g,views}=cached(root,split,row,stable)
  const groups=bank(g,views),at=probe(p,row.width,row.height)
  const values=groups.map(list=>list.map(at))
  for(const x of values.flat())assert.equal(x.length,6),assert(x.every(Number.isFinite))
  return JSON.stringify({id:row.id,code,hash:fingerprint(groups),values})
 }
}
function read(row,root,cache,split){
 const {g,views}=cached(root,split,row,stable)
 const groups=bank(g,views)
 const r=JSON.parse(fs.readFileSync(path.join(cache,split,row.id+'.bin')))
 assert.equal(r.id,row.id)
 assert.equal(r.code,code)
 assert.equal(r.hash,fingerprint(groups))
 assert.deepEqual(groups.map(a=>a.length),r.values.map(a=>a.length))
 return {g,views,probe:(b,i,j)=>r.values[i][j]}
}
module.exports={bank,make,read}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
