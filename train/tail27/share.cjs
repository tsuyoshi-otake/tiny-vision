// Development-only interference test. Feed the four retrained filters to
// the original B projection as well. No refit of that projection or its
// downstream rankers. The isolated detector never changes the release.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {Model,original}=require('../wide26/trace.cjs')
const {batch}=require('../wide26/batch.cjs')
const {unpack}=require('./detector.cjs')
const {score,paired}=require('../wide26/eval.cjs')
const {load}=require('./features.cjs')
function make(file){
 const {head}=unpack(fs.readFileSync(file))
 const net=new Model(original),b=net.grids[1]
 const keep=Array.from({length:8},(_,i)=>i).sort((i,j)=>Math.abs(b.head[j])-Math.abs(b.head[i])).slice(0,4)
 for(const [i,j] of keep.entries()){
  const l=b.conv[4]
  l.bias[j]=l.bias[j+8]=head.bias[i]
  for(let t=0;t<48;t++){
   l.weights[t*16+j]=head.kernel[t*8+i]
   l.weights[t*16+j+8]=head.kernel[t*8+i+4]
  }
 }
 net.kernels=net.kernels.constructor.open([net.person.net,...net.grids])
 assert(net.kernels)
 return (row,p)=>JSON.stringify({id:row.id,boxes:net.run(p,row.width,row.height)})
}
function report(out,manifest,grid,file){
 const rows=JSON.parse(fs.readFileSync(manifest)),cfg=unpack(fs.readFileSync(file))
 assert.equal(rows.length,617)
 const a=[],b=[]
 for(const row of rows){
  const {id,boxes}=JSON.parse(fs.readFileSync(path.join(out,row.id+'.bin')))
  assert.equal(row.id,id)
  a.push(score(row,load(grid,row,cfg.hash).original.filter(t=>t.score>=.7)))
  b.push(score(row,boxes))
 }
 console.log(JSON.stringify(paired(a,b),null,2))
}
if(process.argv[2]==='--report')report(...process.argv.slice(3))
else batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
