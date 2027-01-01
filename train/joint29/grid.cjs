// Apply the learned deltas once to a private v25.3 instance. Both heads
// consume exactly the same B5 activations produced by the adapted scan.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {instrument,digest}=require('../wide26/trace.cjs')
const {project}=require('../wide26/proposals.cjs')
const {batch}=require('../wide26/batch.cjs')
const {extract}=require('../tail27/grid.cjs')
const {decode}=require('./codec.cjs')

function compose(B,{kernel,bias,main}){
 const l=B.conv[4]
 assert.equal(main.bias[1],0,'Horizontal regression must be antisymmetric')
 for(let j=0;j<8;j++){
  l.bias[j]+=bias[j]
  l.bias[j+8]+=bias[j]
  for(let t=0;t<48;t++){
   const d=kernel[8*t+j]
   l.weights[16*t+j]+=d
   l.weights[16*(t^8)+8+j]+=d
  }
 }
 for(let i=0;i<5;i++){
  B.bias[i]+=main.bias[i]
  for(let j=0;j<8;j++){
   const d=main.head[8*i+j]
   B.head[16*i+j]+=d
   B.head[16*i+8+j]+=i===1?-d:d
  }
 }
 return B
}

// Check the actual SIMD copy, including three independent Winograd rows
// of the 3x1 kernel (person/kernels/network.rs, prepare_layer).
function verifyPacked(model){
 const B=model.grids[1],l=B.conv[4],k=model.kernels
 const tail=k.networks.get(B)+4*k.code.network_bias()
 const v=k.floats(tail-4*6*256,6*256)
 const m=-1/6
 for(let i=0;i<256;i++){
  const a=l.weights[i],b=l.weights[i+256],c=l.weights[i+512]
  assert(v[i]===a*.25&&v[i+256]===Math.fround(m*a+m*b+m*c)&&v[i+1280]===c,
   'SIMD B5 weights differ from the adapted model')
 }
 assert.deepEqual(k.floats(tail+4*64,16),l.bias)
 assert.deepEqual(k.floats(tail+4*80,80),B.head)
 assert.deepEqual(k.floats(tail+4*160,5),B.bias)
}
function secondary(head,unused,b,W,H,s){
 return project(head,b,W,H,s,.50,60)
}
function createGrid(body,frozen=false){
 const update=decode(body),engine=instrument(),{model}=engine
 // Development control uses the same auxiliary head, without either update.
 if(!frozen)compose(model.grids[1],update)
 const old=model.kernels
 assert(old,'joint29 requires CPU WebAssembly SIMD')
 const fresh=old.constructor.open([model.person.net,...model.grids])
 assert(fresh,'Could not rebuild SIMD networks')
 // trace.cjs wraps scan with a regular function that uses the receiver's
 // arena. Keep that hook while switching to the newly packed networks.
 fresh.scan=old.scan
 model.kernels=fresh
 verifyPacked(model)
 const adapter={model,run(p,w,h,visit){
  return engine.run(p,w,h,{threshold:-10},(b,W,H,s,top)=>visit(null,b,W,H,s,top))
 }}
 return {model,run(p,w,h){
  const {original,legacy,side}=extract(adapter,p,w,h,[update.side],null,secondary)
  return {original,legacy,side:side[0]}
 }}
}

function make(file,mode='joint'){
 assert(['joint','frozen'].includes(mode))
 const body=fs.readFileSync(file),frozen=mode==='frozen'
 const hashes=[(frozen?'frozen-':'')+digest(body)],grid=createGrid(body,frozen)
 return (row,p)=>{
  const {original,legacy,side}=grid.run(p,row.width,row.height)
  return JSON.stringify({id:row.id,hashes,original,legacy,side:[side]})
 }
}
module.exports={createGrid,compose,verifyPacked}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
